from pathlib import Path
import json
import sys

import numpy as np
import SimpleITK as sitk


PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(PROJECT_ROOT / "src"),
)


from spinepipe.surface import (
    extract_surface_mesh,
    mesh_statistics,
    save_stl,
)


CASE_NAME = "verse820_CT-iso"

DISC_LEVELS = [
    "L1-L2",
    "L2-L3",
    "L3-L4",
    "L4-L5",
]


DISC_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "lumbar_discs"
    / CASE_NAME
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "disc_surfaces"
    / CASE_NAME
)


def mask_volume_ml(
    image: sitk.Image,
) -> float:
    """
    Compute physical mask volume from voxel count
    and image spacing.
    """

    array = sitk.GetArrayFromImage(
        image
    )

    voxel_count = int(
        np.count_nonzero(
            array
        )
    )

    spacing = np.asarray(
        image.GetSpacing(),
        dtype=np.float64,
    )

    voxel_volume_mm3 = float(
        np.prod(
            spacing
        )
    )

    return float(
        voxel_count
        * voxel_volume_mm3
        / 1000.0
    )


def main() -> None:
    print()
    print(
        "Stage 25 — Build lumbar disc surfaces"
    )
    print(
        "----------------------------------------"
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    all_stats = {}

    for level in DISC_LEVELS:
        print()
        print(
            f"Building {level} disc surface..."
        )

        mask_path = (
            DISC_DIR
            / f"{level}_disc.nii.gz"
        )

        if not mask_path.exists():
            raise FileNotFoundError(
                f"Missing disc mask: {mask_path}"
            )

        image = sitk.ReadImage(
            str(mask_path)
        )

        reference_volume_ml = (
            mask_volume_ml(
                image
            )
        )

        mesh = extract_surface_mesh(
            image
        )

        stats = mesh_statistics(
            mesh
        )

        stl_path = (
            OUTPUT_DIR
            / f"{level}_disc.stl"
        )

        save_stl(
            mesh,
            stl_path,
        )

        surface_volume_ml = float(
            stats[
                "mesh_volume_ml"
            ]
        )

        volume_difference_ml = (
            surface_volume_ml
            - reference_volume_ml
        )

        volume_difference_percent = (
            volume_difference_ml
            / reference_volume_ml
            * 100.0
        )

        stats[
            "reference_mask_volume_ml"
        ] = reference_volume_ml

        stats[
            "volume_difference_ml"
        ] = volume_difference_ml

        stats[
            "volume_difference_percent"
        ] = volume_difference_percent

        stats[
            "stl_path"
        ] = (
            stl_path.relative_to(
                PROJECT_ROOT
            ).as_posix()
        )

        all_stats[
            level
        ] = stats

        print(
            f"  Vertices: "
            f"{stats['vertex_count']}"
        )

        print(
            f"  Faces: "
            f"{stats['face_count']}"
        )

        print(
            f"  Watertight: "
            f"{stats['is_watertight']}"
        )

        print(
            f"  Mask volume: "
            f"{reference_volume_ml:.3f} mL"
        )

        print(
            f"  Surface volume: "
            f"{surface_volume_ml:.3f} mL"
        )

        print(
            f"  Volume difference: "
            f"{volume_difference_percent:+.3f}%"
        )

        print(
            f"  Saved: "
            f"{stl_path}"
        )

    report_path = (
        OUTPUT_DIR
        / "disc_surface_stats.json"
    )

    with report_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            all_stats,
            file,
            indent=2,
        )

    print()
    print(
        "========================================"
    )

    print(
        "Disc surface generation complete"
    )

    print(
        "========================================"
    )

    print(
        f"Report: {report_path}"
    )


if __name__ == "__main__":
    main()