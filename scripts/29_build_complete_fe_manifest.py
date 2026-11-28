from pathlib import Path
import csv
import json
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(PROJECT_ROOT / "src"),
)


from spinepipe.complete_fe_manifest import (
    build_complete_fe_manifest,
)


CASE_NAME = "verse820_CT-iso"


BONE_MANIFEST_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "fe_manifest"
    / CASE_NAME
    / "fe_model_manifest.json"
)

DISC_MATERIAL_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "disc_material_properties"
    / CASE_NAME
    / "disc_material_properties.json"
)

DISC_MESH_QC_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "disc_fea_mesh_qc"
    / CASE_NAME
    / "disc_mesh_qc.json"
)

DISC_INTERFACE_QC_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "disc_endplate_qc"
    / CASE_NAME
    / "disc_endplate_surface_qc.json"
)

DISC_MESH_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "disc_fea_mesh"
    / CASE_NAME
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "complete_fe_manifest"
    / CASE_NAME
)


def main() -> None:

    print()
    print(
        "Stage 29 - Complete lumbar FE manifest"
    )
    print(
        "----------------------------------------"
    )

    manifest = build_complete_fe_manifest(
        project_root=PROJECT_ROOT,
        bone_manifest_path=(
            BONE_MANIFEST_PATH
        ),
        disc_material_path=(
            DISC_MATERIAL_PATH
        ),
        disc_mesh_qc_path=(
            DISC_MESH_QC_PATH
        ),
        disc_interface_qc_path=(
            DISC_INTERFACE_QC_PATH
        ),
        disc_mesh_dir=(
            DISC_MESH_DIR
        ),
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest_path = (
        OUTPUT_DIR
        / "lumbar_fe_model_manifest.json"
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

    csv_path = (
        OUTPUT_DIR
        / "fe_component_inventory.csv"
    )

    fieldnames = [
        "component",
        "component_type",
        "mesh_path",
        "tetrahedron_count",
        "prototype_qc_pass",
        "material_model",
        "material_status",
        "isotropic_E_MPa",
        "isotropic_nu",
        "native_Ezz_MPa",
        "contrast_Ezz_MPa",
        "upper_vertebra",
        "lower_vertebra",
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

        for level in [
            "L1",
            "L2",
            "L3",
            "L4",
            "L5",
        ]:
            vertebra = manifest[
                "vertebrae"
            ][
                level
            ]

            writer.writerow(
                {
                    "component": level,
                    "component_type": (
                        "vertebra"
                    ),
                    "mesh_path": (
                        vertebra[
                            "mesh"
                        ][
                            "path"
                        ]
                    ),
                    "tetrahedron_count": (
                        vertebra[
                            "mesh"
                        ][
                            "tetrahedron_count"
                        ]
                    ),
                    "prototype_qc_pass": (
                        vertebra[
                            "mesh_qc"
                        ][
                            "prototype_qc_pass"
                        ]
                    ),
                    "material_model": (
                        "orthotropic_linear_elastic"
                    ),
                    "material_status": (
                        vertebra[
                            "material_assignment_status"
                        ]
                    ),
                    "isotropic_E_MPa": "",
                    "isotropic_nu": "",
                    "native_Ezz_MPa": (
                        vertebra[
                            "material_candidates"
                        ][
                            "native"
                        ][
                            "Ezz_MPa"
                        ]
                    ),
                    "contrast_Ezz_MPa": (
                        vertebra[
                            "material_candidates"
                        ][
                            "contrast"
                        ][
                            "Ezz_MPa"
                        ]
                    ),
                    "upper_vertebra": "",
                    "lower_vertebra": "",
                }
            )

        for level in [
            "L1-L2",
            "L2-L3",
            "L3-L4",
            "L4-L5",
        ]:
            disc = manifest[
                "discs"
            ][
                level
            ]

            material = disc[
                "material"
            ]

            writer.writerow(
                {
                    "component": level,
                    "component_type": (
                        "intervertebral_disc"
                    ),
                    "mesh_path": (
                        disc[
                            "mesh"
                        ][
                            "path"
                        ]
                    ),
                    "tetrahedron_count": (
                        disc[
                            "mesh"
                        ][
                            "tetrahedron_count"
                        ]
                    ),
                    "prototype_qc_pass": (
                        disc[
                            "mesh_qc"
                        ][
                            "prototype_qc_pass"
                        ]
                    ),
                    "material_model": (
                        material[
                            "material_model"
                        ]
                    ),
                    "material_status": (
                        disc[
                            "material_assignment_status"
                        ]
                    ),
                    "isotropic_E_MPa": (
                        material[
                            "youngs_modulus_MPa"
                        ]
                    ),
                    "isotropic_nu": (
                        material[
                            "poisson_ratio"
                        ]
                    ),
                    "native_Ezz_MPa": "",
                    "contrast_Ezz_MPa": "",
                    "upper_vertebra": (
                        disc[
                            "upper_vertebra"
                        ]
                    ),
                    "lower_vertebra": (
                        disc[
                            "lower_vertebra"
                        ]
                    ),
                }
            )

    print()
    print(
        "FE component summary"
    )
    print(
        "----------------------------------------"
    )

    total_tetrahedra = 0

    for component in manifest[
        "component_order"
    ]:

        if component in manifest[
            "vertebrae"
        ]:
            data = manifest[
                "vertebrae"
            ][
                component
            ]

            component_type = "bone"

        else:
            data = manifest[
                "discs"
            ][
                component
            ]

            component_type = "disc"

        count = int(
            data[
                "mesh"
            ][
                "tetrahedron_count"
            ]
        )

        total_tetrahedra += count

        qc_pass = data[
            "mesh_qc"
        ][
            "prototype_qc_pass"
        ]

        print(
            f"{component:<8} "
            f"{component_type:<6} "
            f"{count:>8} tets   "
            f"QC={qc_pass}"
        )

    print()
    print(
        f"Components: "
        f"{manifest['assembly']['component_count']}"
    )

    print(
        f"Vertebrae: "
        f"{manifest['assembly']['vertebra_count']}"
    )

    print(
        f"Discs: "
        f"{manifest['assembly']['disc_count']}"
    )

    print(
        f"Total tetrahedra: "
        f"{total_tetrahedra}"
    )

    print()
    print(
        "ANSYS assembly status: "
        f"{manifest['assembly']['ansys_assembly_status']}"
    )

    print(
        "Contact status: "
        f"{manifest['assembly']['contact_model_status']}"
    )

    print(
        "Loads status: "
        f"{manifest['assembly']['loads_status']}"
    )

    print(
        "Boundary conditions status: "
        f"{manifest['assembly']['boundary_conditions_status']}"
    )

    print()
    print(
        "========================================"
    )

    print(
        "Complete FE manifest created"
    )

    print(
        "========================================"
    )

    print(
        f"Manifest: {manifest_path}"
    )

    print(
        f"Inventory: {csv_path}"
    )


if __name__ == "__main__":
    main()