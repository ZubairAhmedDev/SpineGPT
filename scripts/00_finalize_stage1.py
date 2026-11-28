from pathlib import Path
import argparse
import sys

import SimpleITK as sitk


PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(PROJECT_ROOT / "src"),
)


from spinepipe.inspect_ct import inspect_ct
from spinepipe.io import (
    get_case_name,
    load_ct_image,
)
from spinepipe.preprocess import (
    create_valid_fov_mask,
)
from spinepipe.reporting import (
    save_json_report,
)
from spinepipe.visualize import (
    save_orthogonal_views,
    save_padding_check,
)


RAW_DIR = PROJECT_ROOT / "data" / "raw"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Stage 1 CT validation on one NIfTI case."
    )

    parser.add_argument(
        "--input",
        required=True,
        help="NIfTI filename located inside data/raw/",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    ct_path = RAW_DIR / args.input

    image = load_ct_image(
        ct_path,
        approved_root=RAW_DIR,
    )

    case_name = get_case_name(
        ct_path.name
    )

    output_dir = (
        PROJECT_ROOT
        / "outputs"
        / "inspection"
        / case_name
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    report = inspect_ct(image)

    save_json_report(
        report,
        output_dir / "ct_report.json",
    )

    save_orthogonal_views(
        image,
        output_dir / "orthogonal_views.png",
    )

    padding_value = report[
        "possible_padding_value"
    ]

    if padding_value is not None:
        save_padding_check(
            image,
            output_dir / "padding_check.png",
            candidate_value=padding_value,
        )

        valid_mask = create_valid_fov_mask(
            image,
            padding_value=padding_value,
        )

        sitk.WriteImage(
            valid_mask,
            str(
                output_dir
                / "valid_fov_mask.nii.gz"
            ),
        )

    print()
    print("Stage 1 complete.")
    print(f"Case: {case_name}")
    print(f"Outputs: {output_dir}")
    print()

    print("CT summary")
    print("----------")
    print(f"Size: {report['size_xyz']}")
    print(f"Spacing: {report['spacing_mm_xyz']}")
    print(f"Min intensity: {report['min_intensity']}")
    print(f"Max intensity: {report['max_intensity']}")
    print(
        "Possible padding:",
        report["possible_padding_value"],
    )

    print()

    for warning in report["warnings"]:
        print(f"WARNING: {warning}")


if __name__ == "__main__":
    main()