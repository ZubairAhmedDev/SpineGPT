from pathlib import Path
import csv
import json
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(PROJECT_ROOT / "src"),
)


from spinepipe.fea_mesh_qc import (
    analyze_tetra_mesh,
)


CASE_NAME = "verse820_CT-iso"

LEVELS = [
    "L1",
    "L2",
    "L3",
    "L4",
    "L5",
]

POOR_QUALITY_THRESHOLD = 0.10

MESH_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "fea_mesh"
    / CASE_NAME
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "fea_mesh_qc"
    / CASE_NAME
)


def main() -> None:
    print()
    print(
        "Stage 18 — L1-L5 tetrahedral mesh QC"
    )
    print(
        "----------------------------------------"
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    results = {}

    for level in LEVELS:
        print()
        print(
            f"Analyzing {level}..."
        )

        mesh_path = (
            MESH_DIR
            / f"{level}.msh"
        )

        if not mesh_path.exists():
            raise FileNotFoundError(
                f"Missing mesh: {mesh_path}"
            )

        report = analyze_tetra_mesh(
            mesh_path,
            poor_quality_threshold=(
                POOR_QUALITY_THRESHOLD
            ),
        )

        #
        # _quality_array is NumPy data used internally
        # and should not go into JSON.
        #
        serializable_report = {
            key: value
            for key, value
            in report.items()
            if not key.startswith("_")
        }

        results[
            level
        ] = serializable_report

        quality = report[
            "quality_summary"
        ]

        print(
            f"  Tetrahedra: "
            f"{report['tetrahedron_count']}"
        )

        print(
            f"  Minimum: "
            f"{quality['minimum']:.4f}"
        )

        print(
            f"  P1: "
            f"{quality['percentile_01']:.4f}"
        )

        print(
            f"  P5: "
            f"{quality['percentile_05']:.4f}"
        )

        print(
            f"  Median: "
            f"{quality['median']:.4f}"
        )

        print(
            f"  Elements < 0.10: "
            f"{report['poor_element_count']}"
        )

        print(
            f"  Fraction < 0.10: "
            f"{report['poor_element_fraction']:.4%}"
        )

        print(
            f"  Non-positive: "
            f"{quality['nonpositive_count']}"
        )

    #
    # Combined JSON
    #
    json_path = (
        OUTPUT_DIR
        / "L1_L5_tetra_mesh_qc.json"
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

    #
    # Combined CSV
    #
    csv_path = (
        OUTPUT_DIR
        / "L1_L5_tetra_mesh_qc.csv"
    )

    fieldnames = [
        "level",
        "tetrahedron_count",
        "minimum_minSICN",
        "p1_minSICN",
        "p5_minSICN",
        "median_minSICN",
        "mean_minSICN",
        "poor_element_count",
        "poor_element_fraction",
        "nonpositive_count",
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

        for level in LEVELS:
            report = results[
                level
            ]

            quality = report[
                "quality_summary"
            ]

            writer.writerow(
                {
                    "level": level,
                    "tetrahedron_count": (
                        report[
                            "tetrahedron_count"
                        ]
                    ),
                    "minimum_minSICN": (
                        quality[
                            "minimum"
                        ]
                    ),
                    "p1_minSICN": (
                        quality[
                            "percentile_01"
                        ]
                    ),
                    "p5_minSICN": (
                        quality[
                            "percentile_05"
                        ]
                    ),
                    "median_minSICN": (
                        quality[
                            "median"
                        ]
                    ),
                    "mean_minSICN": (
                        quality[
                            "mean"
                        ]
                    ),
                    "poor_element_count": (
                        report[
                            "poor_element_count"
                        ]
                    ),
                    "poor_element_fraction": (
                        report[
                            "poor_element_fraction"
                        ]
                    ),
                    "nonpositive_count": (
                        quality[
                            "nonpositive_count"
                        ]
                    ),
                }
            )

    print()
    print(
        "========================================"
    )
    print(
        "L1-L5 QC Summary"
    )
    print(
        "========================================"
    )

    print(
        f"{'Level':<6}"
        f"{'Tets':>10}"
        f"{'<0.10':>10}"
        f"{'Percent':>12}"
        f"{'Median':>10}"
        f"{'NonPos':>10}"
    )

    for level in LEVELS:
        report = results[
            level
        ]

        quality = report[
            "quality_summary"
        ]

        print(
            f"{level:<6}"
            f"{report['tetrahedron_count']:>10}"
            f"{report['poor_element_count']:>10}"
            f"{report['poor_element_fraction'] * 100:>11.4f}%"
            f"{quality['median']:>10.4f}"
            f"{quality['nonpositive_count']:>10}"
        )

    print()
    print(
        f"JSON: {json_path}"
    )

    print(
        f"CSV: {csv_path}"
    )


if __name__ == "__main__":
    main()