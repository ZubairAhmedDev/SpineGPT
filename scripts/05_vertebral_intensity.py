from pathlib import Path
import json
import sys

import SimpleITK as sitk


PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(PROJECT_ROOT / "src"),
)


from spinepipe.io import load_ct_image
from spinepipe.vertebral_intensity import (
    extract_masked_values,
    save_histograms,
    summarize_values,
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

SEG_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "segmentation"
    / CASE_NAME
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "vertebral_intensity"
    / CASE_NAME
)


def main() -> None:
    print("Loading CT...")

    ct_image = load_ct_image(
        CT_PATH,
        approved_root=RAW_DIR,
    )

    vertebral_values = {}
    all_stats = {}

    for level in [
        "L1",
        "L2",
        "L3",
        "L4",
        "L5",
    ]:
        print(
            f"Analyzing {level}..."
        )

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

        values = extract_masked_values(
            ct_image,
            mask_image,
            name=level,
        )

        stats = summarize_values(
            values,
            name=level,
        )

        vertebral_values[level] = values
        all_stats[level] = stats

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_path = (
        OUTPUT_DIR
        / "vertebral_intensity_stats.json"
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

    histogram_path = save_histograms(
        vertebral_values,
        OUTPUT_DIR
        / "vertebral_intensity_histograms.png",
    )

    print()
    print(
        "Vertebral Intensity Summary"
    )
    print(
        "----------------------------------------"
    )

    for level, stats in all_stats.items():
        print(
            f"{level}: "
            f"median={stats['median']:.1f} | "
            f"mean={stats['mean']:.1f} | "
            f"P5={stats['percentile_05']:.1f} | "
            f"P95={stats['percentile_95']:.1f} | "
            f"min={stats['minimum']:.1f} | "
            f"max={stats['maximum']:.1f}"
        )

    print()
    print(
        "Stage 4A intensity analysis complete."
    )

    print(
        f"Statistics: {report_path}"
    )

    print(
        f"Histograms: {histogram_path}"
    )


if __name__ == "__main__":
    main()