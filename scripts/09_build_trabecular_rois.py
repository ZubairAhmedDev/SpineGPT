from pathlib import Path
import json
import sys

import SimpleITK as sitk


PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(PROJECT_ROOT / "src"),
)


from spinepipe.trabecular_roi import (
    create_inner_roi,
    roi_statistics,
)


CASE_NAME = "verse820_CT-iso"

BODY_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "vertebral_bodies"
    / CASE_NAME
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "trabecular_rois"
    / CASE_NAME
)


DISTANCES_MM = [
    2.0,
    3.0,
    4.0,
]


def main() -> None:
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    all_results = {}

    for level in [
        "L1",
        "L2",
        "L3",
        "L4",
        "L5",
    ]:
        print()
        print(f"Processing {level}...")

        body_path = (
            BODY_DIR
            / f"{level}_body.nii.gz"
        )

        if not body_path.exists():
            raise FileNotFoundError(
                f"Missing body mask: {body_path}"
            )

        body_mask = sitk.ReadImage(
            str(body_path)
        )

        level_results = {}

        for distance_mm in DISTANCES_MM:
            print(
                f"  Building {distance_mm:.0f} mm inner ROI..."
            )

            roi = create_inner_roi(
                body_mask,
                minimum_distance_mm=distance_mm,
            )

            output_path = (
                OUTPUT_DIR
                / f"{level}_core_{distance_mm:.0f}mm.nii.gz"
            )

            sitk.WriteImage(
                roi,
                str(output_path),
            )

            stats = roi_statistics(
                body_mask,
                roi,
                name=level,
                minimum_distance_mm=distance_mm,
            )

            level_results[
                f"{distance_mm:.0f}mm"
            ] = stats

        all_results[level] = (
            level_results
        )

    report_path = (
        OUTPUT_DIR
        / "trabecular_roi_stats.json"
    )

    with report_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            all_results,
            file,
            indent=2,
        )

    print()
    print("Trabecular ROI Summary")
    print("----------------------------------------")

    for level, candidates in all_results.items():
        print(level)

        for candidate, stats in candidates.items():
            print(
                f"  {candidate}: "
                f"{stats['roi_volume_ml']:.2f} mL | "
                f"{stats['roi_fraction_of_body']:.2%} "
                f"of body | "
                f"{stats['connected_components']} components | "
                f"largest="
                f"{stats['largest_component_fraction']:.2%}"
            )

            for warning in stats["warnings"]:
                print(
                    f"    WARNING: {warning}"
                )

    print()
    print("Trabecular ROI generation complete.")
    print(f"Outputs: {OUTPUT_DIR}")
    print(f"Statistics: {report_path}")


if __name__ == "__main__":
    main()