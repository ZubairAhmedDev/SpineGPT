from pathlib import Path
import sys

import SimpleITK as sitk


PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(PROJECT_ROOT / "src"),
)


from spinepipe.io import load_ct_image
from spinepipe.trabecular_roi_qc import (
    save_trabecular_roi_qc,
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

ROI_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "trabecular_rois"
    / CASE_NAME
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "trabecular_roi_qc"
    / CASE_NAME
)


def main() -> None:
    print("Loading CT...")

    ct_image = load_ct_image(
        CT_PATH,
        approved_root=RAW_DIR,
    )

    body_masks = {}
    roi_masks = {}

    for level in [
        "L1",
        "L2",
        "L3",
        "L4",
        "L5",
    ]:
        print(
            f"Loading {level}..."
        )

        body_path = (
            BODY_DIR
            / f"{level}_body.nii.gz"
        )

        if not body_path.exists():
            raise FileNotFoundError(
                f"Missing body mask: {body_path}"
            )

        body_masks[level] = (
            sitk.ReadImage(
                str(body_path)
            )
        )

        roi_masks[level] = {}

        for distance in [
            "2mm",
            "3mm",
            "4mm",
        ]:
            roi_path = (
                ROI_DIR
                / f"{level}_core_{distance}.nii.gz"
            )

            if not roi_path.exists():
                raise FileNotFoundError(
                    f"Missing ROI: {roi_path}"
                )

            roi_masks[
                level
            ][
                distance
            ] = sitk.ReadImage(
                str(roi_path)
            )

    print(
        "Creating ROI comparison image..."
    )

    result = save_trabecular_roi_qc(
        ct_image,
        body_masks,
        roi_masks,
        OUTPUT_DIR
        / "trabecular_roi_qc.png",
    )

    print()
    print(
        "Trabecular ROI QC complete."
    )

    print(
        f"Output: {result}"
    )


if __name__ == "__main__":
    main()