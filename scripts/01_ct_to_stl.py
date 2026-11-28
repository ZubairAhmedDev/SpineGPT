"""Load a CT scan, inspect HU values, and create a rough bone mask."""

from pathlib import Path
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import SimpleITK as sitk


def find_ct_file(input_path: Path) -> Path:
    """Find a NIfTI CT file from a file path or folder."""

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input path does not exist: {input_path}"
        )

    if input_path.is_file():
        file_name = input_path.name.lower()

        if file_name.endswith(".nii") or file_name.endswith(".nii.gz"):
            return input_path

        raise ValueError(
            f"The input file is not a NIfTI file: {input_path}"
        )

    nii_files = list(input_path.glob("*.nii"))
    nii_gz_files = list(input_path.glob("*.nii.gz"))
    ct_files = sorted(nii_files + nii_gz_files)

    if not ct_files:
        raise FileNotFoundError(
            f"No .nii or .nii.gz files were found in: {input_path}"
        )

    if len(ct_files) > 1:
        print("Multiple CT files were found:")

        for ct_file in ct_files:
            print(f"  - {ct_file.name}")

        print(f"\nUsing the first file: {ct_files[0].name}")

    return ct_files[0]


def get_case_name(ct_path: Path) -> str:
    """Return a clean case name without the NIfTI extension."""

    file_name = ct_path.name

    if file_name.lower().endswith(".nii.gz"):
        return file_name[:-7]

    return ct_path.stem


def load_and_inspect_ct(
    ct_path: Path,
) -> tuple[sitk.Image, np.ndarray]:
    """Read the CT and print its image and HU information."""

    print("=" * 65)
    print("LOADING CT")
    print("=" * 65)
    print(f"CT file: {ct_path}")

    ct_image = sitk.ReadImage(str(ct_path))
    ct_array = sitk.GetArrayFromImage(ct_image).astype(np.float32)

    image_size = ct_image.GetSize()
    spacing = ct_image.GetSpacing()
    origin = ct_image.GetOrigin()
    direction = ct_image.GetDirection()

    print("\nIMAGE INFORMATION")
    print("-" * 65)
    print(f"SimpleITK size (x, y, z): {image_size}")
    print(f"NumPy shape (z, y, x):   {ct_array.shape}")
    print(f"Voxel spacing in mm:     {spacing}")
    print(f"Image origin:            {origin}")
    print(f"Image direction:         {direction}")
    print(f"Pixel type:              {ct_image.GetPixelIDTypeAsString()}")

    print("\nHU STATISTICS")
    print("-" * 65)
    print(f"Minimum HU:      {np.min(ct_array):.2f}")
    print(f"Maximum HU:      {np.max(ct_array):.2f}")
    print(f"Mean HU:         {np.mean(ct_array):.2f}")
    print(f"Median HU:       {np.median(ct_array):.2f}")
    print(f"1st percentile:  {np.percentile(ct_array, 1):.2f}")
    print(f"99th percentile: {np.percentile(ct_array, 99):.2f}")

    number_of_voxels = ct_array.size
    voxel_volume_mm3 = spacing[0] * spacing[1] * spacing[2]
    scan_volume_mm3 = number_of_voxels * voxel_volume_mm3

    print("\nVOLUME INFORMATION")
    print("-" * 65)
    print(f"Number of voxels:       {number_of_voxels:,}")
    print(f"One voxel volume:       {voxel_volume_mm3:.6f} mm³")
    print(f"Total image-box volume: {scan_volume_mm3:,.2f} mm³")

    print("\nCT loaded successfully.")
    print("=" * 65)

    return ct_image, ct_array


def save_ct_views(
    ct_array: np.ndarray,
    spacing: tuple[float, float, float],
    output_path: Path,
) -> None:
    """Save central axial, coronal, and sagittal CT views."""

    z_mid = ct_array.shape[0] // 2
    y_mid = ct_array.shape[1] // 2
    x_mid = ct_array.shape[2] // 2

    axial = ct_array[z_mid, :, :]
    coronal = ct_array[:, y_mid, :]
    sagittal = ct_array[:, :, x_mid]

    figure, axes = plt.subplots(1, 3, figsize=(15, 6))

    axes[0].imshow(
        axial,
        cmap="gray",
        vmin=-500,
        vmax=1500,
        origin="lower",
        aspect=spacing[1] / spacing[0],
    )
    axes[0].set_title("Axial CT View")
    axes[0].axis("off")

    axes[1].imshow(
        coronal,
        cmap="gray",
        vmin=-500,
        vmax=1500,
        origin="lower",
        aspect=spacing[2] / spacing[0],
    )
    axes[1].set_title("Coronal CT View")
    axes[1].axis("off")

    axes[2].imshow(
        sagittal,
        cmap="gray",
        vmin=-500,
        vmax=1500,
        origin="lower",
        aspect=spacing[2] / spacing[1],
    )
    axes[2].set_title("Sagittal CT View")
    axes[2].axis("off")

    figure.suptitle("Central CT Slices")
    figure.tight_layout()
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)

    print(f"CT views saved: {output_path}")


def save_hu_histogram(
    ct_array: np.ndarray,
    threshold: float,
    output_path: Path,
) -> None:
    """Save a histogram showing the CT HU distribution."""

    display_values = ct_array[
        (ct_array >= -1000) & (ct_array <= 2000)
    ]

    figure = plt.figure(figsize=(10, 6))

    plt.hist(
        display_values.ravel(),
        bins=150,
    )

    plt.axvline(
        threshold,
        linestyle="--",
        linewidth=2,
        label=f"Bone threshold = {threshold:.0f} HU",
    )

    plt.xlabel("Hounsfield Units")
    plt.ylabel("Number of voxels")
    plt.title("CT Hounsfield Unit Distribution")
    plt.legend()
    plt.tight_layout()

    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)

    print(f"HU histogram saved: {output_path}")


def create_bone_mask(
    ct_array: np.ndarray,
    threshold: float,
) -> np.ndarray:
    """Create a rough binary bone mask using an HU threshold."""

    bone_mask = ct_array > threshold

    return bone_mask.astype(np.uint8)


def save_mask_as_nifti(
    bone_mask: np.ndarray,
    reference_image: sitk.Image,
    output_path: Path,
) -> None:
    """Save the NumPy bone mask as a NIfTI medical image."""

    mask_image = sitk.GetImageFromArray(bone_mask)

    # Preserve spacing, origin, and orientation from the original CT.
    mask_image.CopyInformation(reference_image)

    sitk.WriteImage(mask_image, str(output_path))

    print(f"Bone mask saved: {output_path}")


def save_mask_views(
    bone_mask: np.ndarray,
    spacing: tuple[float, float, float],
    output_path: Path,
) -> None:
    """Save central axial, coronal, and sagittal mask views."""

    z_mid = bone_mask.shape[0] // 2
    y_mid = bone_mask.shape[1] // 2
    x_mid = bone_mask.shape[2] // 2

    axial = bone_mask[z_mid, :, :]
    coronal = bone_mask[:, y_mid, :]
    sagittal = bone_mask[:, :, x_mid]

    figure, axes = plt.subplots(1, 3, figsize=(15, 6))

    axes[0].imshow(
        axial,
        cmap="gray",
        origin="lower",
        aspect=spacing[1] / spacing[0],
    )
    axes[0].set_title("Axial Bone Mask")
    axes[0].axis("off")

    axes[1].imshow(
        coronal,
        cmap="gray",
        origin="lower",
        aspect=spacing[2] / spacing[0],
    )
    axes[1].set_title("Coronal Bone Mask")
    axes[1].axis("off")

    axes[2].imshow(
        sagittal,
        cmap="gray",
        origin="lower",
        aspect=spacing[2] / spacing[1],
    )
    axes[2].set_title("Sagittal Bone Mask")
    axes[2].axis("off")

    figure.suptitle("Rough HU-Threshold Bone Mask")
    figure.tight_layout()
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)

    print(f"Bone mask views saved: {output_path}")


def save_threshold_summary(
    ct_path: Path,
    ct_array: np.ndarray,
    bone_mask: np.ndarray,
    spacing: tuple[float, float, float],
    threshold: float,
    output_path: Path,
) -> None:
    """Save initial CT and threshold measurements to CSV."""

    voxel_volume_mm3 = spacing[0] * spacing[1] * spacing[2]
    bone_voxel_count = int(np.count_nonzero(bone_mask))
    rough_bone_volume_mm3 = bone_voxel_count * voxel_volume_mm3
    bone_percentage = bone_voxel_count / bone_mask.size * 100

    summary = pd.DataFrame(
        [
            {
                "ct_file": ct_path.name,
                "threshold_hu": threshold,
                "size_x": ct_array.shape[2],
                "size_y": ct_array.shape[1],
                "size_z": ct_array.shape[0],
                "spacing_x_mm": spacing[0],
                "spacing_y_mm": spacing[1],
                "spacing_z_mm": spacing[2],
                "minimum_hu": float(np.min(ct_array)),
                "maximum_hu": float(np.max(ct_array)),
                "mean_hu": float(np.mean(ct_array)),
                "bone_voxel_count": bone_voxel_count,
                "rough_bone_volume_mm3": rough_bone_volume_mm3,
                "bone_percentage_of_image": bone_percentage,
            }
        ]
    )

    summary.to_csv(output_path, index=False)

    print(f"Threshold summary saved: {output_path}")
    print(f"Rough bone voxels:       {bone_voxel_count:,}")
    print(f"Rough bone volume:       {rough_bone_volume_mm3:,.2f} mm³")
    print(f"Bone percentage:         {bone_percentage:.2f}%")


def main() -> None:
    """Run CT visualization and rough bone segmentation."""

    parser = argparse.ArgumentParser(
        description=(
            "Inspect a NIfTI CT scan and create a rough bone mask."
        )
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw"),
        help="Path to a CT file or a folder containing a CT file.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/ct_to_stl"),
        help="Main output folder.",
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=150.0,
        help="HU threshold used to create the rough bone mask.",
    )

    args = parser.parse_args()

    try:
        ct_path = find_ct_file(args.input)
        case_name = get_case_name(ct_path)

        case_output = args.output / case_name
        case_output.mkdir(parents=True, exist_ok=True)

        ct_image, ct_array = load_and_inspect_ct(ct_path)
        spacing = ct_image.GetSpacing()

        save_ct_views(
            ct_array,
            spacing,
            case_output / "ct_views.png",
        )

        save_hu_histogram(
            ct_array,
            args.threshold,
            case_output / "hu_histogram.png",
        )

        bone_mask = create_bone_mask(
            ct_array,
            args.threshold,
        )

        save_mask_as_nifti(
            bone_mask,
            ct_image,
            case_output / "bone_mask_raw.nii.gz",
        )

        save_mask_views(
            bone_mask,
            spacing,
            case_output / "bone_mask_views.png",
        )

        save_threshold_summary(
            ct_path,
            ct_array,
            bone_mask,
            spacing,
            args.threshold,
            case_output / "threshold_summary.csv",
        )

        print("\n" + "=" * 65)
        print("ROUGH BONE SEGMENTATION COMPLETED")
        print("=" * 65)
        print(f"Output folder: {case_output}")
        print("=" * 65)

    except (
        FileNotFoundError,
        ValueError,
        RuntimeError,
        MemoryError,
    ) as error:
        print("\nERROR")
        print("-" * 65)
        print(error)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()