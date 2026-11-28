from pathlib import Path
import csv
import json
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import SimpleITK as sitk


PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(PROJECT_ROOT / "src"),
)


from spinepipe.io import load_ct_image
from spinepipe.vertebral_intensity import (
    extract_masked_values,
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

ROI_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "trabecular_rois"
    / CASE_NAME
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "roi_hu_sensitivity"
    / CASE_NAME
)

LEVELS = [
    "L1",
    "L2",
    "L3",
    "L4",
    "L5",
]

DISTANCES = [
    2,
    3,
    4,
]


def main() -> None:
    print("Loading CT...")

    ct_image = load_ct_image(
        CT_PATH,
        approved_root=RAW_DIR,
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    results = {}

    csv_rows = []

    for level in LEVELS:
        print()
        print(f"Analyzing {level}...")

        results[level] = {}

        for distance in DISTANCES:
            mask_path = (
                ROI_DIR
                / f"{level}_core_{distance}mm.nii.gz"
            )

            if not mask_path.exists():
                raise FileNotFoundError(
                    f"Missing ROI: {mask_path}"
                )

            roi_mask = sitk.ReadImage(
                str(mask_path)
            )

            values = extract_masked_values(
                ct_image,
                roi_mask,
                name=f"{level}_{distance}mm",
            )

            stats = summarize_values(
                values,
                name=f"{level}_{distance}mm",
            )

            results[level][
                f"{distance}mm"
            ] = stats

            csv_rows.append(
                {
                    "vertebra": level,
                    "roi_distance_mm": distance,
                    "voxel_count": stats[
                        "voxel_count"
                    ],
                    "mean": stats[
                        "mean"
                    ],
                    "median": stats[
                        "median"
                    ],
                    "p05": stats[
                        "percentile_05"
                    ],
                    "p25": stats[
                        "percentile_25"
                    ],
                    "p75": stats[
                        "percentile_75"
                    ],
                    "p95": stats[
                        "percentile_95"
                    ],
                    "std": stats[
                        "standard_deviation"
                    ],
                }
            )

            print(
                f"  {distance} mm: "
                f"mean={stats['mean']:.1f} | "
                f"median={stats['median']:.1f} | "
                f"P5={stats['percentile_05']:.1f} | "
                f"P95={stats['percentile_95']:.1f}"
            )

    #
    # Save JSON
    #
    json_path = (
        OUTPUT_DIR
        / "roi_hu_sensitivity.json"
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

    #
    # Save CSV
    #
    csv_path = (
        OUTPUT_DIR
        / "roi_hu_sensitivity.csv"
    )

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "vertebra",
                "roi_distance_mm",
                "voxel_count",
                "mean",
                "median",
                "p05",
                "p25",
                "p75",
                "p95",
                "std",
            ],
        )

        writer.writeheader()
        writer.writerows(
            csv_rows
        )

    #
    # Create comparison chart using medians.
    #
    fig = plt.figure(
        figsize=(10, 6)
    )

    ax = fig.add_subplot(111)

    for level in LEVELS:
        medians = [
            results[level][
                f"{distance}mm"
            ]["median"]
            for distance in DISTANCES
        ]

        ax.plot(
            DISTANCES,
            medians,
            marker="o",
            label=level,
        )

    ax.set_xlabel(
        "Distance inside vertebral-body boundary (mm)"
    )

    ax.set_ylabel(
        "Median CT intensity"
    )

    ax.set_title(
        "Trabecular ROI Sensitivity — Median CT Intensity"
    )

    ax.set_xticks(
        DISTANCES
    )

    ax.grid(
        alpha=0.25
    )

    ax.legend()

    figure_path = (
        OUTPUT_DIR
        / "roi_hu_sensitivity.png"
    )

    fig.tight_layout()

    fig.savefig(
        figure_path,
        dpi=160,
        bbox_inches="tight",
    )

    plt.close(fig)

    #
    # Print sensitivity summary.
    #
    print()
    print("ROI Sensitivity Summary")
    print("----------------------------------------")

    for level in LEVELS:
        median_2 = results[
            level
        ]["2mm"]["median"]

        median_3 = results[
            level
        ]["3mm"]["median"]

        median_4 = results[
            level
        ]["4mm"]["median"]

        change_2_to_3 = (
            median_3 - median_2
        )

        change_3_to_4 = (
            median_4 - median_3
        )

        print(
            f"{level}: "
            f"2mm={median_2:.1f}, "
            f"3mm={median_3:.1f}, "
            f"4mm={median_4:.1f} | "
            f"Δ2→3={change_2_to_3:+.1f}, "
            f"Δ3→4={change_3_to_4:+.1f}"
        )

    print()
    print("ROI HU sensitivity analysis complete.")
    print(f"JSON: {json_path}")
    print(f"CSV: {csv_path}")
    print(f"Figure: {figure_path}")


if __name__ == "__main__":
    main()