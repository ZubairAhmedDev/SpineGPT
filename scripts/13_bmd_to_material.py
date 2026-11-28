from pathlib import Path
import csv
import json
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(PROJECT_ROOT / "src"),
)


from spinepipe.material_properties import (
    build_orthotropic_material,
)


CASE_NAME = "verse820_CT-iso"

INPUT_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "bmd"
    / CASE_NAME
    / "bmd_estimates.json"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "material_properties"
    / CASE_NAME
)


LEVELS = [
    "L1",
    "L2",
    "L3",
    "L4",
    "L5",
]

CALIBRATIONS = [
    "native",
    "contrast",
]


def main() -> None:
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Missing BMD results: {INPUT_PATH}"
        )

    print(
        "Loading BMD estimates..."
    )

    with INPUT_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:
        bmd_results = json.load(
            file
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    results = {}
    csv_rows = []

    for level in LEVELS:
        print()
        print(f"{level}")

        results[level] = {}

        for calibration in CALIBRATIONS:

            #
            # Use median-derived BMD as our current
            # prototype material value.
            #
            bmd = float(
                bmd_results[
                    level
                ][
                    calibration
                ][
                    "bmd_from_median_mg_cm3"
                ]
            )

            material = (
                build_orthotropic_material(
                    bmd
                )
            )

            results[
                level
            ][
                calibration
            ] = material

            csv_rows.append(
                {
                    "vertebra": level,
                    "calibration": calibration,
                    **material,
                }
            )

            print(
                f"  {calibration}: "
                f"BMD={bmd:.2f} mg/cm³ | "
                f"Ezz={material['Ezz_MPa']:.2f} MPa | "
                f"Exx={material['Exx_MPa']:.2f} MPa | "
                f"Eyy={material['Eyy_MPa']:.2f} MPa"
            )

    json_path = (
        OUTPUT_DIR
        / "material_properties.json"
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
        / "material_properties.csv"
    )

    fieldnames = [
        "vertebra",
        "calibration",
        "bmd_mg_cm3",
        "raw_Ezz_MPa",
        "Ezz_MPa",
        "Exx_MPa",
        "Eyy_MPa",
        "Gxy_MPa",
        "Gxz_MPa",
        "Gyz_MPa",
        "nu_xy",
        "nu_xz",
        "nu_yz",
        "minimum_modulus_applied",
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
        writer.writerows(
            csv_rows
        )

    print()
    print(
        "BMD-to-material conversion complete."
    )
    print(
        f"JSON: {json_path}"
    )
    print(
        f"CSV: {csv_path}"
    )

    print()
    print(
        "IMPORTANT: These are prototype homogeneous "
        "vertebra-level material properties."
    )

    print(
        "They are not yet voxel/block-level "
        "heterogeneous FE material maps."
    )


if __name__ == "__main__":
    main()