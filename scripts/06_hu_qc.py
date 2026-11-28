from pathlib import Path
import json
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(PROJECT_ROOT / "src"),
)


from spinepipe.hu_qc import (
    analyze_hu_behavior,
)
from spinepipe.io import (
    load_ct_image,
)


CASE_NAME = "verse820_CT-iso"

RAW_DIR = (
    PROJECT_ROOT
    / "data"
    / "raw"
)

CT_PATH = (
    RAW_DIR
    / "verse820_CT-iso.nii"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "hu_qc"
    / CASE_NAME
)


def main() -> None:
    print("Loading CT...")

    image = load_ct_image(
        CT_PATH,
        approved_root=RAW_DIR,
    )

    report = analyze_hu_behavior(
        image
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        OUTPUT_DIR
        / "hu_qc.json"
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=2,
        )

    print()
    print("HU Validity QC")
    print("--------------------------------")

    print(
        f"Minimum: {report['minimum']}"
    )

    print(
        f"Maximum: {report['maximum']}"
    )

    print(
        "Minimum fraction: "
        f"{report['minimum_fraction']:.4%}"
    )

    print(
        "Values < -1500: "
        f"{report['below_minus_1500_fraction']:.4%}"
    )

    print(
        "Air-like (-1100 to -800): "
        f"{report['air_like_fraction']:.2%}"
    )

    print(
        "Soft-tissue-like (-100 to 100): "
        f"{report['soft_tissue_like_fraction']:.2%}"
    )

    print(
        "Bone-like (150 to 2000): "
        f"{report['bone_like_fraction']:.2%}"
    )

    print(
        "Values > 3000: "
        f"{report['above_3000_fraction']:.4%}"
    )

    print()
    print("Percentiles")
    print("--------------------------------")

    print(
        f"P0.1: {report['percentile_0_1']:.1f}"
    )

    print(
        f"P1:   {report['percentile_1']:.1f}"
    )

    print(
        f"P5:   {report['percentile_5']:.1f}"
    )

    print(
        f"P50:  {report['median']:.1f}"
    )

    print(
        f"P95:  {report['percentile_95']:.1f}"
    )

    print(
        f"P99:  {report['percentile_99']:.1f}"
    )

    print(
        f"P99.9:{report['percentile_99_9']:.1f}"
    )

    print()
    print(
        f"Saved: {output_path}"
    )


if __name__ == "__main__":
    main()