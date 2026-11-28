from pathlib import Path
import sys

import SimpleITK as sitk


PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(PROJECT_ROOT / "src"),
)


from spinepipe.io import load_ct_image
from spinepipe.segmentation_qc import (
    save_segmentation_qc,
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
    / "vertebral_body_qc"
    / CASE_NAME
)


def main() -> None:
    print("Loading CT...")

    ct_image = load_ct_image(
        CT_PATH,
        approved_root=RAW_DIR,
    )

    masks = {}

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

        print(
            f"Loading {level} body..."
        )

        masks[level] = sitk.ReadImage(
            str(mask_path)
        )

    print(
        "Creating vertebral-body QC image..."
    )

    result = save_segmentation_qc(
        ct_image,
        masks,
        OUTPUT_DIR
        / "vertebral_body_qc.png",
        window_min=-300,
        window_max=1500,
    )

    print()
    print(
        "Vertebral-body QC complete."
    )
    print(
        f"Output: {result}"
    )


if __name__ == "__main__":
    main()