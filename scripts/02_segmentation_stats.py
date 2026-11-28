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
from spinepipe.segmentation_stats import (
    analyze_segmentation,
)


RAW_DIR = (
    PROJECT_ROOT
    / "data"
    / "raw"
)

CT_PATH = (
    RAW_DIR
    / "verse820_CT-iso.nii"
)

SEG_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "segmentation"
    / "verse820_CT-iso"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "segmentation_stats"
    / "verse820_CT-iso"
)


def main() -> None:
    print("Loading CT...")

    ct_image = load_ct_image(
        CT_PATH,
        approved_root=RAW_DIR,
    )

    results = {}

    for level in [
        "L1",
        "L2",
        "L3",
        "L4",
        "L5",
    ]:
        print(f"Analyzing {level}...")

        mask_path = (
            SEG_DIR
            / f"vertebrae_{level}.nii.gz"
        )

        if not mask_path.exists():
            raise FileNotFoundError(
                f"Missing mask: {mask_path}"
            )

        mask_image = sitk.ReadImage(
            str(mask_path)
        )

        stats = analyze_segmentation(
            ct_image,
            mask_image,
            name=level,
        )

        results[level] = stats

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_file = (
        OUTPUT_DIR
        / "segmentation_stats.json"
    )

    with output_file.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            results,
            file,
            indent=2,
        )

    print()
    print("Segmentation Integrity Summary")
    print("--------------------------------")

    for level, stats in results.items():
        print(
            f"{level}: "
            f"{stats['volume_ml']:.2f} mL | "
            f"{stats['connected_components']} components | "
            f"largest="
            f"{stats['largest_component_fraction']:.2%}"
        )

        for warning in stats["warnings"]:
            print(
                f"  WARNING: {warning}"
            )

    print()
    print("Segmentation statistics complete.")
    print(f"Saved to: {output_file}")


if __name__ == "__main__":
    main()