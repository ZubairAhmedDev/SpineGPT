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


from spinepipe.disc_qc import (
    analyze_disc_components,
)


CASE_NAME = "verse820_CT-iso"


DISC_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "vertebrae_body"
    / CASE_NAME
    / "intervertebral_discs.nii.gz"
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
    / "disc_qc"
    / CASE_NAME
)


def main() -> None:
    print()
    print(
        "Stage 20 — Intervertebral disc QC"
    )

    print(
        "----------------------------------------"
    )

    if not DISC_PATH.exists():
        raise FileNotFoundError(
            f"Missing disc mask: {DISC_PATH}"
        )

    if not ORIENTATION_PATH.exists():
        raise FileNotFoundError(
            f"Missing orientation report: "
            f"{ORIENTATION_PATH}"
        )

    print(
        "Loading intervertebral disc mask..."
    )

    disc_image = sitk.ReadImage(
        str(DISC_PATH)
    )

    with ORIENTATION_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:
        orientation = json.load(
            file
        )

    components = analyze_disc_components(
        disc_image,
        superior_vector=orientation[
            "superior_unit_vector_xyz"
        ],
        vertebral_centroids=orientation[
            "vertebral_centroids_xyz"
        ],
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    json_path = (
        OUTPUT_DIR
        / "disc_components.json"
    )

    with json_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            {
                "component_count": (
                    len(components)
                ),
                "components": (
                    components
                ),
            },
            file,
            indent=2,
        )

    csv_path = (
        OUTPUT_DIR
        / "disc_components.csv"
    )

    fieldnames = [
        "component_label",
        "voxel_count",
        "volume_ml",
        "centroid_x_mm",
        "centroid_y_mm",
        "centroid_z_mm",
        "superior_axis_projection_mm",
        "nearest_lumbar_pair",
        "distance_to_pair_midpoint_mm",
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

        for item in components:
            centroid = item[
                "centroid_xyz_mm"
            ]

            writer.writerow(
                {
                    "component_label": (
                        item[
                            "component_label"
                        ]
                    ),
                    "voxel_count": (
                        item[
                            "voxel_count"
                        ]
                    ),
                    "volume_ml": (
                        item[
                            "volume_ml"
                        ]
                    ),
                    "centroid_x_mm": (
                        centroid[0]
                    ),
                    "centroid_y_mm": (
                        centroid[1]
                    ),
                    "centroid_z_mm": (
                        centroid[2]
                    ),
                    "superior_axis_projection_mm": (
                        item[
                            "superior_axis_projection_mm"
                        ]
                    ),
                    "nearest_lumbar_pair": (
                        item[
                            "nearest_lumbar_pair"
                        ]
                    ),
                    "distance_to_pair_midpoint_mm": (
                        item[
                            "distance_to_pair_midpoint_mm"
                        ]
                    ),
                }
            )

    print()
    print(
        f"Connected components found: "
        f"{len(components)}"
    )

    print()

    print(
        f"{'#':<5}"
        f"{'Volume mL':>12}"
        f"{'Nearest':>12}"
        f"{'Distance':>12}"
        f"{'Z mm':>12}"
    )

    print(
        "-" * 53
    )

    for index, item in enumerate(
        components,
        start=1,
    ):
        centroid = item[
            "centroid_xyz_mm"
        ]

        print(
            f"{index:<5}"
            f"{item['volume_ml']:>12.3f}"
            f"{item['nearest_lumbar_pair']:>12}"
            f"{item['distance_to_pair_midpoint_mm']:>11.2f}"
            f"{centroid[2]:>12.2f}"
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