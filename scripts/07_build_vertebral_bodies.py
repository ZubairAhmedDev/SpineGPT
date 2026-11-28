from pathlib import Path
import json
import sys

import SimpleITK as sitk


PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(PROJECT_ROOT / "src"),
)


from spinepipe.vertebral_body import (
    body_mask_statistics,
    build_level_body_mask,
)


CASE_NAME = "verse820_CT-iso"

FULL_SEG_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "segmentation"
    / CASE_NAME
)

BODY_SEG_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "vertebrae_body"
    / CASE_NAME
    / "vertebrae_body.nii.gz"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "vertebral_bodies"
    / CASE_NAME
)


def main() -> None:
    if not BODY_SEG_PATH.exists():
        raise FileNotFoundError(
            f"Missing body segmentation: {BODY_SEG_PATH}"
        )

    print("Loading combined vertebral-body mask...")

    combined_body = sitk.ReadImage(
        str(BODY_SEG_PATH)
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    results = {}

    for level in [
        "L1",
        "L2",
        "L3",
        "L4",
        "L5",
    ]:
        print(f"Building {level} body...")

        full_path = (
            FULL_SEG_DIR
            / f"vertebrae_{level}.nii.gz"
        )

        if not full_path.exists():
            raise FileNotFoundError(
                f"Missing vertebra mask: {full_path}"
            )

        full_mask = sitk.ReadImage(
            str(full_path)
        )

        level_body = build_level_body_mask(
            full_mask,
            combined_body,
            name=level,
        )

        output_path = (
            OUTPUT_DIR
            / f"{level}_body.nii.gz"
        )

        sitk.WriteImage(
            level_body,
            str(output_path),
        )

        stats = body_mask_statistics(
            full_mask,
            level_body,
            name=level,
        )

        results[level] = stats

    report_path = (
        OUTPUT_DIR
        / "vertebral_body_stats.json"
    )

    with report_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            results,
            file,
            indent=2,
        )

    print()
    print("Vertebral Body Summary")
    print("----------------------------------------")

    for level, stats in results.items():
        print(
            f"{level}: "
            f"{stats['body_volume_ml']:.2f} mL | "
            f"{stats['body_fraction_of_full_vertebra']:.2%} "
            f"of full vertebra | "
            f"{stats['connected_components']} components | "
            f"largest="
            f"{stats['largest_component_fraction']:.2%}"
        )

        for warning in stats["warnings"]:
            print(
                f"  WARNING: {warning}"
            )

    print()
    print("Vertebral-body extraction complete.")
    print(f"Outputs: {OUTPUT_DIR}")
    print(f"Statistics: {report_path}")


if __name__ == "__main__":
    main()