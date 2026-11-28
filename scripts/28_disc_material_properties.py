from pathlib import Path
import csv
import json


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CASE_NAME = "verse820_CT-iso"

DISC_LEVELS = [
    "L1-L2",
    "L2-L3",
    "L3-L4",
    "L4-L5",
]


OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "disc_material_properties"
    / CASE_NAME
)


# -------------------------------------------------
# Prototype V1 whole-disc material
# -------------------------------------------------

YOUNGS_MODULUS_MPA = 8.0
POISSON_RATIO = 0.45


SOURCE = {
    "description": (
        "Prototype homogeneous effective "
        "intervertebral-disc material."
    ),
    "reference": (
        "Yang H, Jekir MG, Davis MW, Keaveny TM. "
        "Effective modulus of the human "
        "intervertebral disc and its effect on "
        "vertebral bone stress. "
        "Journal of Biomechanics. 2016."
    ),
    "doi": (
        "10.1016/j.jbiomech.2016.02.045"
    ),
}


def main() -> None:
    print()
    print(
        "Stage 28 — Disc material properties"
    )
    print(
        "----------------------------------------"
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    materials = {}

    for level in DISC_LEVELS:

        material = {
            "material_name": (
                "prototype_homogeneous_disc"
            ),
            "material_model": (
                "isotropic_linear_elastic"
            ),
            "youngs_modulus_MPa": (
                YOUNGS_MODULUS_MPA
            ),
            "poisson_ratio": (
                POISSON_RATIO
            ),
            "units": {
                "elastic_modulus": "MPa",
                "length": "mm",
            },
            "prototype_only": True,
            "patient_specific": False,
            "limitations": [
                (
                    "Whole intervertebral disc "
                    "represented as one homogeneous "
                    "material."
                ),
                (
                    "Annulus fibrosus and nucleus "
                    "pulposus are not separated."
                ),
                (
                    "Nonlinear and fiber-reinforced "
                    "disc behavior is not represented."
                ),
                (
                    "Material should be upgraded and "
                    "validated for final biomechanical "
                    "claims."
                ),
            ],
        }

        materials[level] = material

        print()
        print(
            f"{level}"
        )
        print(
            f"  Model: "
            f"{material['material_model']}"
        )
        print(
            f"  E: "
            f"{YOUNGS_MODULUS_MPA:.2f} MPa"
        )
        print(
            f"  Poisson ratio: "
            f"{POISSON_RATIO:.2f}"
        )

    output = {
        "case_name": CASE_NAME,
        "prototype_version": "V1",
        "source": SOURCE,
        "materials": materials,
    }

    json_path = (
        OUTPUT_DIR
        / "disc_material_properties.json"
    )

    with json_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            output,
            file,
            indent=2,
        )

    csv_path = (
        OUTPUT_DIR
        / "disc_material_properties.csv"
    )

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        fieldnames = [
            "disc_level",
            "material_model",
            "youngs_modulus_MPa",
            "poisson_ratio",
            "prototype_only",
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for level, material in materials.items():

            writer.writerow(
                {
                    "disc_level": level,
                    "material_model": (
                        material[
                            "material_model"
                        ]
                    ),
                    "youngs_modulus_MPa": (
                        material[
                            "youngs_modulus_MPa"
                        ]
                    ),
                    "poisson_ratio": (
                        material[
                            "poisson_ratio"
                        ]
                    ),
                    "prototype_only": True,
                }
            )

    print()
    print(
        "========================================"
    )

    print(
        "Disc material definition complete"
    )

    print(
        "========================================"
    )

    print(
        f"JSON: {json_path}"
    )

    print(
        f"CSV: {csv_path}"
    )


if __name__ == "__main__":
    main()