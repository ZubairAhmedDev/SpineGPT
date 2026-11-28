from pathlib import Path
import json
import sys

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

SEG_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "segmentation"
    / CASE_NAME
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "surfaces"
    / CASE_NAME
)


def main() -> None:
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    all_stats = {}

    for level in [
        "L1",
        "L2",
        "L3",
        "L4",
        "L5",
    ]:
        print()
        print(f"Processing {level}...")

        mask_path = (
            SEG_DIR
            / f"vertebrae_{level}.nii.gz"
        )

        if not mask_path.exists():
            raise FileNotFoundError(
                f"Missing mask: {mask_path}"
            )

        mask_image = sitk.ReadImage(
            str(mask_path)
        )

        print("  Extracting surface...")

        mesh = extract_surface_mesh(
            mask_image
        )

        stats = mesh_statistics(
            mesh
        )

        stl_path = (
            OUTPUT_DIR
            / f"{level}.stl"
        )

        save_stl(
            mesh,
            stl_path,
        )

        all_stats[level] = stats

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
            f"  Surface area: "
            f"{stats['surface_area_mm2']:.2f} mm²"
        )

        print(
            f"  Mesh volume: "
            f"{stats['mesh_volume_ml']:.2f} mL"
        )

        print(
            f"  Saved: {stl_path}"
        )

    report_path = (
        OUTPUT_DIR
        / "mesh_stats.json"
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
    print("Stage 3 surface extraction complete.")
    print(f"Outputs: {OUTPUT_DIR}")
    print(f"Statistics: {report_path}")


if __name__ == "__main__":
    main()