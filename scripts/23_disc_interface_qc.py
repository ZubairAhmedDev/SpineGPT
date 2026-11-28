from pathlib import Path
import csv
import json
import sys

import SimpleITK as sitk


PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(PROJECT_ROOT / "src"),
)


from spinepipe.disc_interface_qc import (
    analyze_disc_interface,
)


CASE_NAME = "verse820_CT-iso"


PAIRS = [
    ("L1", "L2"),
    ("L2", "L3"),
    ("L3", "L4"),
    ("L4", "L5"),
]


BODY_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "vertebral_bodies"
    / CASE_NAME
)

DISC_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "lumbar_discs"
    / CASE_NAME
)

ORIENTATION_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "orientation_qc"
    / CASE_NAME
    / "orientation_qc.json"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "disc_interface_qc"
    / CASE_NAME
)


def main() -> None:
    print()
    print(
        "Stage 23 — Disc-vertebra interface QC"
    )
    print(
        "----------------------------------------"
    )

    with ORIENTATION_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:
        orientation = json.load(
            file
        )

    superior_vector = orientation[
        "superior_unit_vector_xyz"
    ]

    results = {}

    for upper, lower in PAIRS:
        level = (
            f"{upper}-{lower}"
        )

        print()
        print(
            f"Analyzing {level}..."
        )

        upper_body = sitk.ReadImage(
            str(
                BODY_DIR
                / f"{upper}_body.nii.gz"
            )
        )

        lower_body = sitk.ReadImage(
            str(
                BODY_DIR
                / f"{lower}_body.nii.gz"
            )
        )

        disc = sitk.ReadImage(
            str(
                DISC_DIR
                / f"{level}_disc.nii.gz"
            )
        )

        report = analyze_disc_interface(
            upper_body=upper_body,
            lower_body=lower_body,
            disc=disc,
            superior_vector=(
                superior_vector
            ),
        )

        results[
            level
        ] = report

        upper_result = report[
            "upper_interface"
        ]

        lower_result = report[
            "lower_interface"
        ]

        print(
            f"  Disc volume: "
            f"{report['disc_volume_ml']:.3f} mL"
        )

        print()
        print(
            f"  {upper} ↔ disc"
        )

        print(
            f"    Minimum distance: "
            f"{upper_result['minimum_mm']:.3f} mm"
        )

        print(
            f"    P10 distance: "
            f"{upper_result['p10_mm']:.3f} mm"
        )

        print(
            f"    P25 distance: "
            f"{upper_result['p25_mm']:.3f} mm"
        )

        print(
            f"    Within 1 mm: "
            f"{upper_result['fraction_within_1_mm']:.2%}"
        )

        print(
            f"    Within 2 mm: "
            f"{upper_result['fraction_within_2_mm']:.2%}"
        )

        print(
            f"    Overlap volume: "
            f"{upper_result['overlap_volume_mm3']:.3f} mm^3"
        )

        print()
        print(
            f"  Disc ↔ {lower}"
        )

        print(
            f"    Minimum distance: "
            f"{lower_result['minimum_mm']:.3f} mm"
        )

        print(
            f"    P10 distance: "
            f"{lower_result['p10_mm']:.3f} mm"
        )

        print(
            f"    P25 distance: "
            f"{lower_result['p25_mm']:.3f} mm"
        )

        print(
            f"    Within 1 mm: "
            f"{lower_result['fraction_within_1_mm']:.2%}"
        )

        print(
            f"    Within 2 mm: "
            f"{lower_result['fraction_within_2_mm']:.2%}"
        )

        print(
            f"    Overlap volume: "
            f"{lower_result['overlap_volume_mm3']:.3f} mm^3"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    json_path = (
        OUTPUT_DIR
        / "disc_interface_qc.json"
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
        / "disc_interface_qc.csv"
    )

    fieldnames = [
        "disc_level",
        "interface",
        "minimum_mm",
        "p10_mm",
        "p25_mm",
        "median_mm",
        "fraction_within_0_5_mm",
        "fraction_within_1_mm",
        "fraction_within_2_mm",
        "overlap_voxel_count",
        "overlap_volume_mm3",
    ]

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for level, report in results.items():
            for interface_name in [
                "upper_interface",
                "lower_interface",
            ]:
                item = report[
                    interface_name
                ]

                writer.writerow(
                    {
                        "disc_level": level,
                        "interface": (
                            interface_name
                        ),
                        "minimum_mm": (
                            item["minimum_mm"]
                        ),
                        "p10_mm": (
                            item["p10_mm"]
                        ),
                        "p25_mm": (
                            item["p25_mm"]
                        ),
                        "median_mm": (
                            item["median_mm"]
                        ),
                        "fraction_within_0_5_mm": (
                            item[
                                "fraction_within_0_5_mm"
                            ]
                        ),
                        "fraction_within_1_mm": (
                            item[
                                "fraction_within_1_mm"
                            ]
                        ),
                        "fraction_within_2_mm": (
                            item[
                                "fraction_within_2_mm"
                            ]
                        ),
                        "overlap_voxel_count": (
                            item[
                                "overlap_voxel_count"
                            ]
                        ),
                        "overlap_volume_mm3": (
                            item[
                                "overlap_volume_mm3"
                            ]
                        ),
                    }
                )

    print()
    print(
        "========================================"
    )

    print(
        "Interface QC complete"
    )

    print(
        "========================================"
    )

    print(
        f"JSON: {json_path}"
    )

    print(
        f"CSV: {csv_path}"
    )


if __name__ == "__main__":
    main()