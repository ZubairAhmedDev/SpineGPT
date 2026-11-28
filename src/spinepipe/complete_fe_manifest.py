from __future__ import annotations

from pathlib import Path
from typing import Any

import math


from spinepipe.fe_manifest import (
    load_json,
    project_relative_path,
)


DISC_PAIRS = [
    ("L1", "L2"),
    ("L2", "L3"),
    ("L3", "L4"),
    ("L4", "L5"),
]


def validate_disc_material(
    material: dict[str, Any],
    *,
    level: str,
) -> None:
    """
    Validate the prototype homogeneous
    intervertebral-disc material.
    """

    required = [
        "material_model",
        "youngs_modulus_MPa",
        "poisson_ratio",
    ]

    for field in required:
        if field not in material:
            raise ValueError(
                f"{level}: missing disc material "
                f"field '{field}'."
            )

    youngs_modulus = float(
        material["youngs_modulus_MPa"]
    )

    poisson_ratio = float(
        material["poisson_ratio"]
    )

    if not math.isfinite(
        youngs_modulus
    ):
        raise ValueError(
            f"{level}: Young's modulus "
            "is not finite."
        )

    if youngs_modulus <= 0:
        raise ValueError(
            f"{level}: Young's modulus "
            "must be positive."
        )

    if not math.isfinite(
        poisson_ratio
    ):
        raise ValueError(
            f"{level}: Poisson ratio "
            "is not finite."
        )

    if not (
        -1.0 < poisson_ratio < 0.5
    ):
        raise ValueError(
            f"{level}: invalid Poisson ratio "
            f"{poisson_ratio}."
        )


def build_complete_fe_manifest(
    *,
    project_root: Path,
    bone_manifest_path: Path,
    disc_material_path: Path,
    disc_mesh_qc_path: Path,
    disc_interface_qc_path: Path,
    disc_mesh_dir: Path,
) -> dict[str, Any]:

    bone_manifest = load_json(
        bone_manifest_path
    )

    disc_material_data = load_json(
        disc_material_path
    )

    disc_mesh_qc = load_json(
        disc_mesh_qc_path
    )

    disc_interface_qc = load_json(
        disc_interface_qc_path
    )

    case_name = bone_manifest.get(
        "case_name"
    )

    if not isinstance(
        case_name,
        str,
    ):
        raise ValueError(
            "Bone manifest is missing case_name."
        )

    material_case = (
        disc_material_data.get(
            "case_name"
        )
    )

    if (
        material_case is not None
        and material_case != case_name
    ):
        raise ValueError(
            "Disc material case does not match "
            "bone manifest case."
        )

    disc_materials = (
        disc_material_data.get(
            "materials"
        )
    )

    if not isinstance(
        disc_materials,
        dict,
    ):
        raise ValueError(
            "Missing disc material definitions."
        )

    discs = {}

    connection_plan = []

    for upper, lower in DISC_PAIRS:

        level = f"{upper}-{lower}"

        if level not in disc_materials:
            raise ValueError(
                f"Missing disc material for {level}."
            )

        if level not in disc_mesh_qc:
            raise ValueError(
                f"Missing disc mesh QC for {level}."
            )

        if level not in disc_interface_qc:
            raise ValueError(
                f"Missing interface QC for {level}."
            )

        material = disc_materials[
            level
        ]

        validate_disc_material(
            material,
            level=level,
        )

        mesh_path = (
            disc_mesh_dir
            / f"{level}_disc.msh"
        )

        if not mesh_path.exists():
            raise FileNotFoundError(
                f"Missing disc FE mesh: "
                f"{mesh_path}"
            )

        qc = disc_mesh_qc[
            level
        ]

        quality = qc.get(
            "quality_summary"
        )

        if not isinstance(
            quality,
            dict,
        ):
            raise ValueError(
                f"{level}: missing "
                "quality_summary."
            )

        nonpositive = int(
            quality[
                "nonpositive_count"
            ]
        )

        prototype_qc_pass = (
            nonpositive == 0
        )

        discs[level] = {
            "upper_vertebra": upper,
            "lower_vertebra": lower,

            "mesh": {
                "path": (
                    project_relative_path(
                        mesh_path,
                        project_root,
                    )
                ),
                "format": "gmsh_msh",
                "length_unit": "mm",
                "element_type": (
                    "linear_tetrahedron_4_node"
                ),
                "tetrahedron_count": int(
                    qc[
                        "tetrahedron_count"
                    ]
                ),
            },

            "mesh_qc": {
                "prototype_qc_pass": (
                    prototype_qc_pass
                ),
                "diagnostic_threshold_minSICN": (
                    float(
                        qc[
                            "poor_quality_threshold"
                        ]
                    )
                ),
                "minimum_minSICN": float(
                    quality[
                        "minimum"
                    ]
                ),
                "p1_minSICN": float(
                    quality[
                        "percentile_01"
                    ]
                ),
                "p5_minSICN": float(
                    quality[
                        "percentile_05"
                    ]
                ),
                "median_minSICN": float(
                    quality[
                        "median"
                    ]
                ),
                "mean_minSICN": float(
                    quality[
                        "mean"
                    ]
                ),
                "poor_element_count": int(
                    qc[
                        "poor_element_count"
                    ]
                ),
                "poor_element_fraction": float(
                    qc[
                        "poor_element_fraction"
                    ]
                ),
                "nonpositive_element_count": (
                    nonpositive
                ),
            },

            "material": material,

            "material_assignment_status": (
                "prototype_assigned"
            ),

            "interface_qc": (
                disc_interface_qc[
                    level
                ]
            ),

            "contact_definition_status": (
                "pending_ansys_setup"
            ),
        }

        connection_plan.extend(
            [
                {
                    "component_a": upper,
                    "component_b": level,
                    "interface": (
                        f"{upper}_to_{level}"
                    ),
                    "status": (
                        "pending_contact_definition"
                    ),
                },
                {
                    "component_a": level,
                    "component_b": lower,
                    "interface": (
                        f"{level}_to_{lower}"
                    ),
                    "status": (
                        "pending_contact_definition"
                    ),
                },
            ]
        )

    component_order = [
        "L1",
        "L1-L2",
        "L2",
        "L2-L3",
        "L3",
        "L3-L4",
        "L4",
        "L4-L5",
        "L5",
    ]

    limitations = [
        (
            "CT contrast status has not yet been "
            "verified, so final vertebral "
            "HU-to-BMD calibration remains pending."
        ),
        (
            "Bone material properties are "
            "homogeneous per vertebra in this "
            "prototype."
        ),
        (
            "A single global superior-inferior "
            "material direction is used for "
            "vertebral material orientation."
        ),
        (
            "Each intervertebral disc is currently "
            "represented as one homogeneous "
            "isotropic linear-elastic material."
        ),
        (
            "Annulus fibrosus and nucleus pulposus "
            "are not separated in the current "
            "prototype."
        ),
        (
            "Bone-disc contact definitions have "
            "not yet been assigned."
        ),
        (
            "Facet joints and spinal ligaments are "
            "not yet represented."
        ),
        (
            "The current model contains L1-L5 and "
            "the L1-L2 through L4-L5 discs. "
            "L5-S1 and the sacrum are not included."
        ),
        (
            "Loads and boundary conditions have "
            "not yet been defined."
        ),
        (
            "Prototype mesh QC does not replace "
            "formal mesh-convergence validation."
        ),
    ]

    return {
        "schema_version": 2,

        "case_name": case_name,

        "model_scope": (
            "prototype_CT_derived_"
            "L1_L5_bone_disc_FE_model"
        ),

        "units": (
            bone_manifest[
                "units"
            ]
        ),

        "coordinate_system": (
            bone_manifest[
                "coordinate_system"
            ]
        ),

        "component_order": (
            component_order
        ),

        "material_models": {
            "vertebrae": (
                bone_manifest[
                    "material_model"
                ]
            ),
            "discs": {
                "type": (
                    "isotropic_linear_elastic"
                ),
                "spatial_assignment": (
                    "homogeneous_per_disc_prototype"
                ),
                "prototype_version": (
                    disc_material_data.get(
                        "prototype_version"
                    )
                ),
                "source": (
                    disc_material_data.get(
                        "source"
                    )
                ),
            },
        },

        "vertebrae": (
            bone_manifest[
                "vertebrae"
            ]
        ),

        "discs": discs,

        "assembly": {
            "component_count": 9,
            "vertebra_count": 5,
            "disc_count": 4,

            "connection_plan": (
                connection_plan
            ),

            "contact_model_status": (
                "pending_ansys_definition"
            ),

            "facet_joint_status": (
                "not_yet_included"
            ),

            "ligament_status": (
                "not_yet_included"
            ),

            "loads_status": (
                "not_yet_defined"
            ),

            "boundary_conditions_status": (
                "not_yet_defined"
            ),

            "ansys_assembly_status": (
                "not_yet_built"
            ),
        },

        "source_files": {
            "bone_fe_manifest": (
                project_relative_path(
                    bone_manifest_path,
                    project_root,
                )
            ),
            "disc_material_properties": (
                project_relative_path(
                    disc_material_path,
                    project_root,
                )
            ),
            "disc_mesh_qc": (
                project_relative_path(
                    disc_mesh_qc_path,
                    project_root,
                )
            ),
            "disc_interface_qc": (
                project_relative_path(
                    disc_interface_qc_path,
                    project_root,
                )
            ),
        },

        "limitations": limitations,
    }