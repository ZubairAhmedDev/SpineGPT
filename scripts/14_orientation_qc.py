from pathlib import Path
import json
import sys

import SimpleITK as sitk


PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(PROJECT_ROOT / "src"),
)


from spinepipe.io import load_ct_image
from spinepipe.orientation import (
    analyze_spinal_orientation,
    mask_centroid_physical,
)


CASE_NAME = "verse820_CT-iso"

RAW_DIR = (
    PROJECT_ROOT
    / "data"
    / "raw"
)

CT_PATH = (
    RAW_DIR
    / "verse820_CT-iso.nii"
)

BODY_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "vertebral_bodies"
    / CASE_NAME
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "orientation_qc"
    / CASE_NAME
)


def main() -> None:
    print("Loading CT...")

    ct_image = load_ct_image(
        CT_PATH,
        approved_root=RAW_DIR,
    )

    print()
    print("Finding vertebral-body centroids...")

    centroids = {}

    for level in [
        "L1",
        "L2",
        "L3",
        "L4",
        "L5",
    ]:
        mask_path = (
            BODY_DIR
            / f"{level}_body.nii.gz"
        )

        if not mask_path.exists():
            raise FileNotFoundError(
                f"Missing body mask: {mask_path}"
            )

        mask = sitk.ReadImage(
            str(mask_path)
        )

        centroid = mask_centroid_physical(
            mask,
            name=level,
        )

        centroids[level] = centroid

        print(
            f"{level}: "
            f"x={centroid[0]:.2f}, "
            f"y={centroid[1]:.2f}, "
            f"z={centroid[2]:.2f}"
        )

    report = analyze_spinal_orientation(
        ct_image,
        centroids,
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        OUTPUT_DIR
        / "orientation_qc.json"
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=2,
        )

    vector = report[
        "superior_unit_vector_xyz"
    ]

    alignment = report[
        "alignment_with_physical_axes"
    ]

    print()
    print("Orientation QC")
    print("----------------------------------------")

    print(
        "Image orientation code: "
        f"{report['image_orientation_code']}"
    )

    print(
        "L5 -> L1 superior unit vector:"
    )

    print(
        f"  X = {vector[0]:+.4f}"
    )

    print(
        f"  Y = {vector[1]:+.4f}"
    )

    print(
        f"  Z = {vector[2]:+.4f}"
    )

    print()
    print(
        "Alignment with physical axes:"
    )

    print(
        f"  X: {alignment['physical_x']:+.4f}"
    )

    print(
        f"  Y: {alignment['physical_y']:+.4f}"
    )

    print(
        f"  Z: {alignment['physical_z']:+.4f}"
    )

    print()
    print(
        f"Saved: {output_path}"
    )


if __name__ == "__main__":
    main()
    