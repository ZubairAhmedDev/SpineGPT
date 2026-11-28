from __future__ import annotations

from pathlib import Path
from typing import Any

import json
import math


LEVELS = [
    "L1",
    "L2",
    "L3",
    "L4",
    "L5",
]


REQUIRED_MATERIAL_FIELDS = [
    "bmd_mg_cm3",
    "Ezz_MPa",
    "Exx_MPa",
    "Eyy_MPa",
    "Gxy_MPa",
    "Gxz_MPa",
    "Gyz_MPa",
    "nu_xy",
    "nu_xz",
    "nu_yz",
]


def load_json(
    path: Path,
) -> dict[str, Any]:
    """
    Load a JSON file and require a dictionary
    at the top level.
    """

    if not path.exists():
        raise FileNotFoundError(
            f"Missing JSON file: {path}"
        )

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        data = json.load(file)

    if not isinstance(
        data,
        dict,
    ):
        raise ValueError(
            f"Expected JSON object in {path}"
        )

    return data


def project_relative_path(
    path: Path,
    project_root: Path,
) -> str:
    """
    Store portable project-relative paths
    instead of machine-specific absolute paths.
    """

    resolved_path = path.resolve()
    resolved_root = project_root.resolve()

    try:
        relative = resolved_path.relative_to(
            resolved_root
        )
    except ValueError as exc:
        raise ValueError(
            f"Path is outside project root: {path}"
        ) from exc

    return relative.as_posix()


def validate_unit_vector(
    vector: list[float],
    *,
    tolerance: float = 1e-5,
) -> None:
    """
    Confirm that an orientation vector is
    approximately unit length.
    """

    if len(vector) != 3:
        raise ValueError(
            "Orientation vector must contain 3 values."
        )

    magnitude = math.sqrt(
        sum(
            float(value) ** 2
            for value in vector
        )
    )

    if abs(
        magnitude - 1.0
    ) > tolerance:
        raise ValueError(
            "Superior direction is not unit length. "
            f"Magnitude={magnitude}"
        )


def validate_material(
    material: dict[str, Any],
    *,
    level: str,
    calibration: str,
) -> None:
    """
    Validate one vertebral material definition.
    """

    for field in REQUIRED_MATERIAL_FIELDS:
        if field not in material:
            raise ValueError(
                f"{level}/{calibration}: "
                f"missing material field '{field}'."
            )

        value = float(
            material[field]
        )

        if not math.isfinite(
            value
        ):
            raise ValueError(
                f"{level}/{calibration}: "
                f"non-finite value for '{field}'."
            )

    for field in [
        "Ezz_MPa",
        "Exx_MPa",
        "Eyy_MPa",
        "Gxy_MPa",
        "Gxz_MPa",
        "Gyz_MPa",
    ]:
        if float(
            material[field]
        ) <= 0:
            raise ValueError(
                f"{level}/{calibration}: "
                f"{field} must be positive."
            )


def build_fe_manifest(
    *,
    project_root: Path,
    case_name: str,
    material_path: Path,
    orientation_path: Path,
    mesh_qc_path: Path,
    mesh_dir: Path,
) -> dict[str, Any]:
    """
    Build a portable FE-model manifest connecting:

    - tetrahedral meshes
    - mesh QC
    - orthotropic material candidates
    - anatomical orientation

    No CT calibration is automatically selected.
    """

    materials = load_json(
        material_path
    )

    orientation = load_json(
        orientation_path
    )

    mesh_qc = load_json(
        mesh_qc_path
    )

    superior_vector = orientation.get(
        "superior_unit_vector_xyz"
    )

    if not isinstance(
        superior_vector,
        list,
    ):
        raise ValueError(
            "Missing superior_unit_vector_xyz."
        )

    superior_vector = [
        float(value)
        for value
        in superior_vector
    ]

    validate_unit_vector(
        superior_vector
    )

    vertebrae = {}

    for level in LEVELS:
        if level not in materials:
            raise ValueError(
                f"Missing material data for {level}."
            )

        if level not in mesh_qc:
            raise ValueError(
                f"Missing mesh QC data for {level}."
            )

        mesh_path = (
            mesh_dir
            / f"{level}.msh"
        )

        if not mesh_path.exists():
            raise FileNotFoundError(
                f"Missing FE mesh: {mesh_path}"
            )

        native = materials[
            level
        ].get(
            "native"
        )

        contrast = materials[
            level
        ].get(
            "contrast"
        )

        if not isinstance(
            native,
            dict,
        ):
            raise ValueError(
                f"{level}: missing native material."
            )

        if not isinstance(
            contrast,
            dict,
        ):
            raise ValueError(
                f"{level}: missing contrast material."
            )

        validate_material(
            native,
            level=level,
            calibration="native",
        )

        validate_material(
            contrast,
            level=level,
            calibration="contrast",
        )

        qc = mesh_qc[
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
                f"{level}: missing quality_summary."
            )

        nonpositive = int(
            quality[
                "nonpositive_count"
            ]
        )

        prototype_qc_pass = (
            nonpositive == 0
        )

        vertebrae[
            level
        ] = {
            "mesh": {
                "path": project_relative_path(
                    mesh_path,
                    project_root,
                ),
                "format": "gmsh_msh",
                "length_unit": "mm",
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
                "diagnostic_threshold_minSICN": float(
                    qc[
                        "poor_quality_threshold"
                    ]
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
            "material_candidates": {
                "native": native,
                "contrast": contrast,
            },
            "material_assignment_status": (
                "pending_ct_contrast_verification"
            ),
        }

    return {
        "schema_version": 1,
        "case_name": case_name,
        "model_scope": (
            "prototype_CT_derived_L1_L5_bone_FE_model"
        ),
        "units": {
            "length": "mm",
            "elastic_modulus": "MPa",
            "shear_modulus": "MPa",
            "bmd": "mg/cm^3",
        },
        "coordinate_system": {
            "image_orientation_code": orientation[
                "image_orientation_code"
            ],
            "global_superior_unit_vector_xyz": (
                superior_vector
            ),
            "material_axis_mapping": {
                "material_z": (
                    "global_superior_direction"
                ),
                "status": (
                    "prototype_global_orientation"
                ),
            },
        },
        "material_model": {
            "type": "orthotropic_linear_elastic",
            "spatial_assignment": (
                "homogeneous_per_vertebra_prototype"
            ),
            "selected_ct_calibration": None,
            "calibration_status": (
                "pending_verification"
            ),
            "available_calibrations": [
                "native",
                "contrast",
            ],
        },
        "vertebrae": vertebrae,
        "source_files": {
            "material_properties": (
                project_relative_path(
                    material_path,
                    project_root,
                )
            ),
            "orientation_qc": (
                project_relative_path(
                    orientation_path,
                    project_root,
                )
            ),
            "mesh_qc": (
                project_relative_path(
                    mesh_qc_path,
                    project_root,
                )
            ),
        },
        "limitations": [
            (
                "CT contrast status has not yet been "
                "verified, so no final HU-to-BMD "
                "calibration is selected."
            ),
            (
                "Material properties are homogeneous "
                "per vertebra in this prototype."
            ),
            (
                "A single global superior-inferior "
                "material direction is used for L1-L5."
            ),
            (
                "The current manifest contains bone "
                "meshes only; discs, facet interactions, "
                "ligaments, loads, and boundary "
                "conditions are not yet included."
            ),
            (
                "Prototype mesh QC does not replace "
                "later mesh-convergence validation."
            ),
        ],
    }