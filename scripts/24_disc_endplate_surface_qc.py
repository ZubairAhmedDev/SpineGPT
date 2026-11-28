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


from spinepipe.disc_endplate_qc import (
    analyze_disc_surface_interfaces,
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

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "disc_endplate_qc"
    / CASE_NAME
)


def main() -> None:
    print()
    print(
        "Stage 24 — Disc/endplate surface QC"
    )
    print(
        "----------------------------------------"
    )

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

        report = (
            analyze_disc_surface_interfaces(
                upper_body=upper_body,
                lower_body=lower_body,
                disc=disc,
            )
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
            f"  Disc surface voxels: "
            f"{report['disc_surface_voxel_count']}"
        )

        print()
        print(
            f"  {upper} ↔ disc surface"
        )

        print(
            f"    Surface voxels: "
            f"{upper_result['surface_voxel_count']}"
        )

        print(
            f"    Minimum: "
            f"{upper_result['minimum_mm']:.3f} mm"
        )

        print(
            f"    P10: "
            f"{upper_result['p10_mm']:.3f} mm"
        )

        print(
            f"    P25: "
            f"{upper_result['p25_mm']:.3f} mm"
        )

        print(
            f"    Median: "
            f"{upper_result['median_mm']:.3f} mm"
        )

        print(
            f"    Within 1 mm: "
            f"{upper_result['fraction_within_1_mm']:.2%}"
        )

        print(
            f"    Within 1.5 mm: "
            f"{upper_result['fraction_within_1_5_mm']:.2%}"
        )

        print(
            f"    Within 2 mm: "
            f"{upper_result['fraction_within_2_mm']:.2%}"
        )

        print(
            f"    Overlap surface voxels: "
            f"{upper_result['overlap_surface_voxel_count']}"
        )

        print()
        print(
            f"  Disc surface ↔ {lower}"
        )

        print(
            f"    Surface voxels: "
            f"{lower_result['surface_voxel_count']}"
        )

        print(
            f"    Minimum: "
            f"{lower_result['minimum_mm']:.3f} mm"
        )

        print(
            f"    P10: "
            f"{lower_result['p10_mm']:.3f} mm"
        )

        print(
            f"    P25: "
            f"{lower_result['p25_mm']:.3f} mm"
        )

        print(
            f"    Median: "
            f"{lower_result['median_mm']:.3f} mm"
        )

        print(
            f"    Within 1 mm: "
            f"{lower_result['fraction_within_1_mm']:.2%}"
        )

        print(
            f"    Within 1.5 mm: "
            f"{lower_result['fraction_within_1_5_mm']:.2%}"
        )

        print(
            f"    Within 2 mm: "
            f"{lower_result['fraction_within_2_mm']:.2%}"
        )

        print(
            f"    Overlap surface voxels: "
            f"{lower_result['overlap_surface_voxel_count']}"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    json_path = (
        OUTPUT_DIR
        / "disc_endplate_surface_qc.json"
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
        / "disc_endplate_surface_qc.csv"
    )

    fieldnames = [
        "disc_level",
        "interface",
        "surface_voxel_count",
        "minimum_mm",
        "p10_mm",
        "p25_mm",
        "median_mm",
        "p75_mm",
        "fraction_within_0_5_mm",
        "fraction_within_1_mm",
        "fraction_within_1_5_mm",
        "fraction_within_2_mm",
        "overlap_surface_voxel_count",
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
                        **item,
                    }
                )

    print()
    print(
        "========================================"
    )
    print(
        "Surface-interface QC complete"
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