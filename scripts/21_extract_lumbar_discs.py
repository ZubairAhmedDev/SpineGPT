from pathlib import Path
import json
import sys

import SimpleITK as sitk


PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(PROJECT_ROOT / "src"),
)


from spinepipe.disc_extract import (
    TARGET_LEVELS,
    extract_disc_masks,
    select_lumbar_disc_components,
)


CASE_NAME = "verse820_CT-iso"


DISC_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "vertebrae_body"
    / CASE_NAME
    / "intervertebral_discs.nii.gz"
)

DISC_COMPONENTS_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "disc_qc"
    / CASE_NAME
    / "disc_components.json"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "lumbar_discs"
    / CASE_NAME
)


def main() -> None:
    print()
    print(
        "Stage 21 — Extract lumbar discs"
    )
    print(
        "----------------------------------------"
    )

    if not DISC_PATH.exists():
        raise FileNotFoundError(
            f"Missing disc mask: {DISC_PATH}"
        )

    if not DISC_COMPONENTS_PATH.exists():
        raise FileNotFoundError(
            f"Missing disc component report: "
            f"{DISC_COMPONENTS_PATH}"
        )

    combined_disc_image = sitk.ReadImage(
        str(DISC_PATH)
    )

    with DISC_COMPONENTS_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:
        component_report = json.load(
            file
        )

    components = component_report[
        "components"
    ]

    selections = (
        select_lumbar_disc_components(
            components,
            maximum_midpoint_distance_mm=5.0,
        )
    )

    masks = extract_disc_masks(
        combined_disc_image,
        selections,
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_report = {}

    for level in TARGET_LEVELS:
        mask = masks[
            level
        ]

        selection = selections[
            level
        ]

        filename = (
            f"{level}_disc.nii.gz"
        )

        output_path = (
            OUTPUT_DIR
            / filename
        )

        sitk.WriteImage(
            mask,
            str(output_path),
        )

        output_report[level] = {
            "component_label": int(
                selection[
                    "component_label"
                ]
            ),
            "volume_ml": float(
                selection[
                    "volume_ml"
                ]
            ),
            "distance_to_pair_midpoint_mm": float(
                selection[
                    "distance_to_pair_midpoint_mm"
                ]
            ),
            "output_mask": (
                output_path.relative_to(
                    PROJECT_ROOT
                ).as_posix()
            ),
        }

        print()
        print(
            f"{level}"
        )

        print(
            f"  Volume: "
            f"{selection['volume_ml']:.3f} mL"
        )

        print(
            f"  Midpoint distance: "
            f"{selection['distance_to_pair_midpoint_mm']:.2f} mm"
        )

        print(
            f"  Saved: {output_path}"
        )

    report_path = (
        OUTPUT_DIR
        / "lumbar_disc_selection.json"
    )

    with report_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            output_report,
            file,
            indent=2,
        )

    print()
    print(
        "Lumbar disc extraction complete."
    )

    print(
        f"Report: {report_path}"
    )


if __name__ == "__main__":
    main()
    