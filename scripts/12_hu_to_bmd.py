from pathlib import Path
import csv
import json
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(PROJECT_ROOT / "src"),
)


from spinepipe.bmd import (
    convert_hu_summary,
)


CASE_NAME = "verse820_CT-iso"

ROI_DISTANCE = "3mm"

INPUT_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "roi_hu_sensitivity"
    / CASE_NAME
    / "roi_hu_sensitivity.json"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "bmd"
    / CASE_NAME
)


LEVELS = [
    "L1",
    "L2",
    "L3",
    "L4",
    "L5",
]

CALIBRATIONS = [
    "native",
    "contrast",
]


def main() -> None:
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Missing HU results: {INPUT_PATH}"
        )

    print(
        "Loading 3 mm trabecular ROI HU results..."
    )

    with INPUT_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:
        hu_results = json.load(
            file
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    results = {}
    csv_rows = []

    for level in LEVELS:
        roi_stats = (
            hu_results[
                level
            ][
                ROI_DISTANCE
            ]
        )

        mean_hu = float(
            roi_stats[
                "mean"
            ]
        )

        median_hu = float(
            roi_stats[
                "median"
            ]
        )

        results[
            level
        ] = {}

        print()
        print(
            f"{level}: "
            f"mean HU={mean_hu:.1f}, "
            f"median HU={median_hu:.1f}"
        )

        for calibration in CALIBRATIONS:
            converted = convert_hu_summary(
                mean_hu=mean_hu,
                median_hu=median_hu,
                calibration=calibration,
            )

            results[
                level
            ][
                calibration
            ] = converted

            csv_rows.append(
                {
                    "vertebra": level,
                    "roi": ROI_DISTANCE,
                    "calibration": calibration,
                    "mean_hu": (
                        converted[
                            "mean_hu"
                        ]
                    ),
                    "median_hu": (
                        converted[
                            "median_hu"
                        ]
                    ),
                    "bmd_from_mean_mg_cm3": (
                        converted[
                            "bmd_from_mean_mg_cm3"
                        ]
                    ),
                    "bmd_from_median_mg_cm3": (
                        converted[
                            "bmd_from_median_mg_cm3"
                        ]
                    ),
                }
            )

            print(
                f"  {calibration}: "
                f"BMD(mean)="
                f"{converted['bmd_from_mean_mg_cm3']:.2f} mg/cm³ | "
                f"BMD(median)="
                f"{converted['bmd_from_median_mg_cm3']:.2f} mg/cm³"
            )

    json_path = (
        OUTPUT_DIR
        / "bmd_estimates.json"
    )

    with json_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            results,
            file,
            indent=2,
        )

    csv_path = (
        OUTPUT_DIR
        / "bmd_estimates.csv"
    )

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "vertebra",
                "roi",
                "calibration",
                "mean_hu",
                "median_hu",
                "bmd_from_mean_mg_cm3",
                "bmd_from_median_mg_cm3",
            ],
        )

        writer.writeheader()
        writer.writerows(
            csv_rows
        )

    print()
    print(
        "HU-to-BMD conversion complete."
    )

    print(
        f"JSON: {json_path}"
    )

    print(
        f"CSV: {csv_path}"
    )

    print()
    print(
        "IMPORTANT: These are estimated "
        "QCT-equivalent BMD values."
    )

    print(
        "Native and contrast results are both retained "
        "until CT acquisition context is confirmed."
    )


if __name__ == "__main__":
    main()