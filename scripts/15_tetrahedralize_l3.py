from pathlib import Path
import json
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(PROJECT_ROOT / "src"),
)


from spinepipe.fea_mesh import (
    tetrahedralize_stl,
)


CASE_NAME = "verse820_CT-iso"

SURFACE_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "surfaces"
    / CASE_NAME
)

INPUT_STL = (
    SURFACE_DIR
    / "L3.stl"
)

SURFACE_STATS_PATH = (
    SURFACE_DIR
    / "mesh_stats.json"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "fea_mesh"
    / CASE_NAME
)

OUTPUT_MESH = (
    OUTPUT_DIR
    / "L3.msh"
)


def main() -> None:
    print()
    print("Stage 15 — L3 tetrahedral meshing")
    print("----------------------------------------")

    if not SURFACE_STATS_PATH.exists():
        raise FileNotFoundError(
            f"Missing surface statistics: "
            f"{SURFACE_STATS_PATH}"
        )

    with SURFACE_STATS_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:
        surface_stats = json.load(
            file
        )

    expected_volume_ml = float(
        surface_stats[
            "L3"
        ][
            "mesh_volume_ml"
        ]
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    report = tetrahedralize_stl(
        INPUT_STL,
        OUTPUT_MESH,
        model_name="L3",
    )

    tetra_volume_ml = float(
        report[
            "tetrahedral_volume_ml"
        ]
    )

    volume_difference_ml = (
        tetra_volume_ml
        - expected_volume_ml
    )

    volume_difference_percent = (
        volume_difference_ml
        / expected_volume_ml
        * 100.0
    )

    report[
        "reference_surface_volume_ml"
    ] = expected_volume_ml

    report[
        "volume_difference_ml"
    ] = volume_difference_ml

    report[
        "volume_difference_percent"
    ] = volume_difference_percent

    report_path = (
        OUTPUT_DIR
        / "L3_tetra_mesh_stats.json"
    )

    with report_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=2,
        )

    quality = report[
        "quality_minSICN"
    ]

    print()
    print("L3 Tetrahedral Mesh Summary")
    print("----------------------------------------")

    print(
        f"Nodes: "
        f"{report['node_count']}"
    )

    print(
        f"Tetrahedra: "
        f"{report['tetrahedron_count']}"
    )

    print()
    print(
        f"Surface volume: "
        f"{expected_volume_ml:.3f} mL"
    )

    print(
        f"Tetra mesh volume: "
        f"{tetra_volume_ml:.3f} mL"
    )

    print(
        f"Volume difference: "
        f"{volume_difference_percent:+.3f}%"
    )

    print()
    print("minSICN Quality")
    print("----------------------------------------")

    print(
        f"Minimum: "
        f"{quality['minimum']:.4f}"
    )

    print(
        f"P1: "
        f"{quality['percentile_01']:.4f}"
    )

    print(
        f"P5: "
        f"{quality['percentile_05']:.4f}"
    )

    print(
        f"Median: "
        f"{quality['median']:.4f}"
    )

    print(
        f"Mean: "
        f"{quality['mean']:.4f}"
    )

    print(
        f"Non-positive elements: "
        f"{quality['nonpositive_count']}"
    )

    print()
    print(
        f"Mesh: {OUTPUT_MESH}"
    )

    print(
        f"Report: {report_path}"
    )


if __name__ == "__main__":
    main()