from pathlib import Path
import csv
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

DISC_LEVELS = [
    "L1-L2",
    "L2-L3",
    "L3-L4",
    "L4-L5",
]


SURFACE_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "disc_surfaces"
    / CASE_NAME
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "disc_fea_mesh"
    / CASE_NAME
)

SURFACE_STATS_PATH = (
    SURFACE_DIR
    / "disc_surface_stats.json"
)


def main() -> None:
    print()
    print(
        "Stage 26 — Disc tetrahedral meshing"
    )
    print(
        "----------------------------------------"
    )

    if not SURFACE_STATS_PATH.exists():
        raise FileNotFoundError(
            f"Missing surface statistics: "
            f"{SURFACE_STATS_PATH}"
        )

    with SURFACE_STATS_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:
        surface_stats = json.load(file)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    results = {}

    for level in DISC_LEVELS:
        print()
        print("=" * 50)
        print(
            f"Meshing {level} disc"
        )
        print("=" * 50)

        stl_path = (
            SURFACE_DIR
            / f"{level}_disc.stl"
        )

        mesh_path = (
            OUTPUT_DIR
            / f"{level}_disc.msh"
        )

        report = tetrahedralize_stl(
            stl_path,
            mesh_path,
            model_name=f"{level}_disc",
        )

        reference_volume_ml = float(
            surface_stats[
                level
            ][
                "mesh_volume_ml"
            ]
        )

        tetra_volume_ml = float(
            report[
                "tetrahedral_volume_ml"
            ]
        )

        difference_percent = (
            (
                tetra_volume_ml
                - reference_volume_ml
            )
            / reference_volume_ml
            * 100.0
        )

        report[
            "reference_surface_volume_ml"
        ] = reference_volume_ml

        report[
            "volume_difference_percent"
        ] = difference_percent

        results[
            level
        ] = report

        quality = report[
            "quality_minSICN"
        ]

        print()
        print(
            f"{level} disc summary"
        )
        print(
            "----------------------------------------"
        )

        print(
            f"Nodes: "
            f"{report['node_count']}"
        )

        print(
            f"Tetrahedra: "
            f"{report['tetrahedron_count']}"
        )

        print(
            f"Surface volume: "
            f"{reference_volume_ml:.3f} mL"
        )

        print(
            f"Tetra volume: "
            f"{tetra_volume_ml:.3f} mL"
        )

        print(
            f"Volume difference: "
            f"{difference_percent:+.4f}%"
        )

        print(
            f"Minimum minSICN: "
            f"{quality['minimum']:.4f}"
        )

        print(
            f"P1 minSICN: "
            f"{quality['percentile_01']:.4f}"
        )

        print(
            f"P5 minSICN: "
            f"{quality['percentile_05']:.4f}"
        )

        print(
            f"Median minSICN: "
            f"{quality['median']:.4f}"
        )

        print(
            f"Non-positive: "
            f"{quality['nonpositive_count']}"
        )

    json_path = (
        OUTPUT_DIR
        / "disc_tetra_mesh_stats.json"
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
        / "disc_tetra_mesh_stats.csv"
    )

    fieldnames = [
        "disc_level",
        "node_count",
        "tetrahedron_count",
        "reference_surface_volume_ml",
        "tetrahedral_volume_ml",
        "volume_difference_percent",
        "minimum_minSICN",
        "p1_minSICN",
        "p5_minSICN",
        "median_minSICN",
        "mean_minSICN",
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

        for level in DISC_LEVELS:
            report = results[
                level
            ]

            quality = report[
                "quality_minSICN"
            ]

            writer.writerow(
                {
                    "disc_level": level,
                    "node_count": (
                        report["node_count"]
                    ),
                    "tetrahedron_count": (
                        report[
                            "tetrahedron_count"
                        ]
                    ),
                    "reference_surface_volume_ml": (
                        report[
                            "reference_surface_volume_ml"
                        ]
                    ),
                    "tetrahedral_volume_ml": (
                        report[
                            "tetrahedral_volume_ml"
                        ]
                    ),
                    "volume_difference_percent": (
                        report[
                            "volume_difference_percent"
                        ]
                    ),
                    "minimum_minSICN": (
                        quality["minimum"]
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
                        quality["median"]
                    ),
                    "mean_minSICN": (
                        quality["mean"]
                    ),
                    "nonpositive_count": (
                        quality[
                            "nonpositive_count"
                        ]
                    ),
                }
            )

    print()
    print("=" * 50)
    print(
        "Disc tetrahedral meshing complete"
    )
    print("=" * 50)

    print(
        f"JSON: {json_path}"
    )

    print(
        f"CSV: {csv_path}"
    )


if __name__ == "__main__":
    main()