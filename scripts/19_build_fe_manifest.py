from pathlib import Path
import csv
import json
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(PROJECT_ROOT / "src"),
)


from spinepipe.fe_manifest import (
    LEVELS,
    build_fe_manifest,
)


CASE_NAME = "verse820_CT-iso"


MATERIAL_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "material_properties"
    / CASE_NAME
    / "material_properties.json"
)

ORIENTATION_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "orientation_qc"
    / CASE_NAME
    / "orientation_qc.json"
)

MESH_QC_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "fea_mesh_qc"
    / CASE_NAME
    / "L1_L5_tetra_mesh_qc.json"
)

MESH_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "fea_mesh"
    / CASE_NAME
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "fe_manifest"
    / CASE_NAME
)


def main() -> None:
    print()
    print(
        "Stage 19 — Build FE model manifest"
    )
    print(
        "----------------------------------------"
    )

    manifest = build_fe_manifest(
        project_root=PROJECT_ROOT,
        case_name=CASE_NAME,
        material_path=MATERIAL_PATH,
        orientation_path=ORIENTATION_PATH,
        mesh_qc_path=MESH_QC_PATH,
        mesh_dir=MESH_DIR,
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    #
    # Master JSON manifest
    #
    manifest_path = (
        OUTPUT_DIR
        / "fe_model_manifest.json"
    )

    with manifest_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            manifest,
            file,
            indent=2,
        )

    #
    # ANSYS-oriented material table.
    #
    # Both calibration candidates are retained.
    #
    material_csv_path = (
        OUTPUT_DIR
        / "ansys_material_candidates.csv"
    )

    fieldnames = [
        "level",
        "calibration",
        "bmd_mg_cm3",
        "Exx_MPa",
        "Eyy_MPa",
        "Ezz_MPa",
        "Gxy_MPa",
        "Gxz_MPa",
        "Gyz_MPa",
        "nu_xy",
        "nu_xz",
        "nu_yz",
    ]

    with material_csv_path.open(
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
            vertebra = manifest[
                "vertebrae"
            ][
                level
            ]

            for calibration in [
                "native",
                "contrast",
            ]:
                material = vertebra[
                    "material_candidates"
                ][
                    calibration
                ]

                writer.writerow(
                    {
                        "level": level,
                        "calibration": (
                            calibration
                        ),
                        "bmd_mg_cm3": (
                            material[
                                "bmd_mg_cm3"
                            ]
                        ),
                        "Exx_MPa": (
                            material[
                                "Exx_MPa"
                            ]
                        ),
                        "Eyy_MPa": (
                            material[
                                "Eyy_MPa"
                            ]
                        ),
                        "Ezz_MPa": (
                            material[
                                "Ezz_MPa"
                            ]
                        ),
                        "Gxy_MPa": (
                            material[
                                "Gxy_MPa"
                            ]
                        ),
                        "Gxz_MPa": (
                            material[
                                "Gxz_MPa"
                            ]
                        ),
                        "Gyz_MPa": (
                            material[
                                "Gyz_MPa"
                            ]
                        ),
                        "nu_xy": (
                            material[
                                "nu_xy"
                            ]
                        ),
                        "nu_xz": (
                            material[
                                "nu_xz"
                            ]
                        ),
                        "nu_yz": (
                            material[
                                "nu_yz"
                            ]
                        ),
                    }
                )

    vector = manifest[
        "coordinate_system"
    ][
        "global_superior_unit_vector_xyz"
    ]

    print()
    print(
        "Global material superior direction:"
    )

    print(
        f"  X = {vector[0]:+.6f}"
    )

    print(
        f"  Y = {vector[1]:+.6f}"
    )

    print(
        f"  Z = {vector[2]:+.6f}"
    )

    print()
    print(
        "Vertebral FE model summary"
    )

    print(
        "----------------------------------------"
    )

    for level in LEVELS:
        vertebra = manifest[
            "vertebrae"
        ][
            level
        ]

        native = vertebra[
            "material_candidates"
        ][
            "native"
        ]

        contrast = vertebra[
            "material_candidates"
        ][
            "contrast"
        ]

        print()
        print(
            f"{level}:"
        )

        print(
            f"  Mesh: "
            f"{vertebra['mesh']['path']}"
        )

        print(
            f"  Tetrahedra: "
            f"{vertebra['mesh']['tetrahedron_count']}"
        )

        print(
            f"  Mesh QC pass: "
            f"{vertebra['mesh_qc']['prototype_qc_pass']}"
        )

        print(
            f"  Native Ezz: "
            f"{native['Ezz_MPa']:.2f} MPa"
        )

        print(
            f"  Contrast Ezz: "
            f"{contrast['Ezz_MPa']:.2f} MPa"
        )

    print()
    print(
        "Calibration selection:"
    )

    print(
        "  PENDING — CT contrast status "
        "has not been verified."
    )

    print()
    print(
        f"Manifest: {manifest_path}"
    )

    print(
        f"Material table: {material_csv_path}"
    )


if __name__ == "__main__":
    main()