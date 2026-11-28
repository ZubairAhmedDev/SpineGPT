from pathlib import Path
import sys

import SimpleITK as sitk


PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(PROJECT_ROOT / "src"),
)


from spinepipe.io import load_ct_image
from spinepipe.segmentation_qc import save_segmentation_qc


RAW_DIR = PROJECT_ROOT / "data" / "raw"

CT_PATH = RAW_DIR / "verse820_CT-iso.nii"

SEG_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "segmentation"
    / "verse820_CT-iso"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "segmentation_qc"
    / "verse820_CT-iso"
)


def main() -> None:
    print("Loading CT...")

    ct_image = load_ct_image(
        CT_PATH,
        approved_root=RAW_DIR,
    )

    masks = {}

    for level in ["L1", "L2", "L3", "L4", "L5"]:
        mask_path = SEG_DIR / f"vertebrae_{level}.nii.gz"

        if not mask_path.exists():
            raise FileNotFoundError(
                f"Missing segmentation mask: {mask_path}"
            )

        print(f"Loading {level}: {mask_path.name}")

        masks[level] = sitk.ReadImage(
            str(mask_path)
        )

    print("Creating segmentation QC image...")

    result = save_segmentation_qc(
        ct_image,
        masks,
        OUTPUT_DIR / "segmentation_qc.png",
    )

    print()
    print("Segmentation QC complete.")
    print(f"Output: {result}")


if __name__ == "__main__":
    main()