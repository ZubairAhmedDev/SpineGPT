from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(PROJECT_ROOT / "src"),
)


from spinepipe.fea_mesh_qc import (
    analyze_tetra_mesh,
    save_poor_element_locations,
    save_qc_report,
    save_quality_histogram,
)


CASE_NAME = "verse820_CT-iso"

FEA_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "fea_mesh"
    / CASE_NAME
)

MESH_PATH = (
    FEA_DIR
    / "L3.msh"
)

STL_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "surfaces"
    / CASE_NAME
    / "L3.stl"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "fea_mesh_qc"
    / CASE_NAME
)

POOR_QUALITY_THRESHOLD = 0.10


def main() -> None:
    print()
    print(
        "Stage 16 — L3 tetrahedral mesh QC"
    )

    print(
        "----------------------------------------"
    )

    print(
        "Analyzing tetrahedral quality..."
    )

    report = analyze_tetra_mesh(
        MESH_PATH,
        poor_quality_threshold=(
            POOR_QUALITY_THRESHOLD
        ),
    )

    quality = report[
        "_quality_array"
    ]

    histogram_path = (
        save_quality_histogram(
            quality,
            OUTPUT_DIR
            / "L3_quality_histogram.png",
            poor_quality_threshold=(
                POOR_QUALITY_THRESHOLD
            ),
        )
    )

    location_path = (
        save_poor_element_locations(
            STL_PATH,
            report[
                "poor_elements"
            ],
            OUTPUT_DIR
            / "L3_poor_element_locations.png",
        )
    )

    json_path, csv_path = (
        save_qc_report(
            report,
            OUTPUT_DIR,
        )
    )

    summary = report[
        "quality_summary"
    ]

    print()
    print(
        "L3 Mesh QC Summary"
    )

    print(
        "----------------------------------------"
    )

    print(
        f"Tetrahedra: "
        f"{report['tetrahedron_count']}"
    )

    print(
        f"Minimum minSICN: "
        f"{summary['minimum']:.4f}"
    )

    print(
        f"P1: "
        f"{summary['percentile_01']:.4f}"
    )

    print(
        f"P5: "
        f"{summary['percentile_05']:.4f}"
    )

    print(
        f"Median: "
        f"{summary['median']:.4f}"
    )

    print(
        f"Mean: "
        f"{summary['mean']:.4f}"
    )

    print(
        f"Non-positive: "
        f"{summary['nonpositive_count']}"
    )

    print()
    print(
        f"Elements < "
        f"{POOR_QUALITY_THRESHOLD:.2f}: "
        f"{report['poor_element_count']}"
    )

    print(
        "Fraction below threshold: "
        f"{report['poor_element_fraction']:.4%}"
    )

    print()

    if report[
        "poor_elements"
    ]:
        worst = report[
            "poor_elements"
        ][0]

        print(
            "Worst element:"
        )

        print(
            f"  Tag: "
            f"{worst['element_tag']}"
        )

        print(
            f"  minSICN: "
            f"{worst['quality_minSICN']:.4f}"
        )

        print(
            "  Centroid: "
            f"("
            f"{worst['centroid_x_mm']:.2f}, "
            f"{worst['centroid_y_mm']:.2f}, "
            f"{worst['centroid_z_mm']:.2f}"
            f") mm"
        )

    print()
    print(
        f"Histogram: {histogram_path}"
    )

    print(
        f"Location QC: {location_path}"
    )

    print(
        f"JSON: {json_path}"
    )

    print(
        f"CSV: {csv_path}"
    )


if __name__ == "__main__":
    main()