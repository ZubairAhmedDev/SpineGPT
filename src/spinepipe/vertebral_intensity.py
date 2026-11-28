from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import SimpleITK as sitk

from spinepipe.segmentation_qc import validate_same_geometry


def extract_masked_values(
    ct_image: sitk.Image,
    mask_image: sitk.Image,
    *,
    name: str,
) -> np.ndarray:
    """
    Extract CT intensity values inside one vertebral mask.

    Values are intentionally called 'intensity' rather than HU
    until the CT scaling has been scientifically verified.
    """

    validate_same_geometry(
        ct_image,
        mask_image,
        name=name,
    )

    ct_array = sitk.GetArrayViewFromImage(
        ct_image
    )

    mask_array = sitk.GetArrayViewFromImage(
        mask_image
    )

    values = ct_array[
        mask_array > 0
    ].astype(
        np.float64,
        copy=False,
    )

    if values.size == 0:
        raise ValueError(
            f"{name}: segmentation contains no voxels."
        )

    finite_values = values[
        np.isfinite(values)
    ]

    if finite_values.size == 0:
        raise ValueError(
            f"{name}: no finite CT values were found."
        )

    return finite_values


def summarize_values(
    values: np.ndarray,
    *,
    name: str,
) -> dict[str, Any]:
    """Calculate descriptive statistics for vertebral intensities."""

    percentiles = np.percentile(
        values,
        [
            1,
            5,
            25,
            50,
            75,
            95,
            99,
        ],
    )

    return {
        "vertebra": name,
        "voxel_count": int(values.size),
        "minimum": float(
            np.min(values)
        ),
        "percentile_01": float(
            percentiles[0]
        ),
        "percentile_05": float(
            percentiles[1]
        ),
        "percentile_25": float(
            percentiles[2]
        ),
        "median": float(
            percentiles[3]
        ),
        "mean": float(
            np.mean(values)
        ),
        "percentile_75": float(
            percentiles[4]
        ),
        "percentile_95": float(
            percentiles[5]
        ),
        "percentile_99": float(
            percentiles[6]
        ),
        "maximum": float(
            np.max(values)
        ),
        "standard_deviation": float(
            np.std(values)
        ),
    }


def save_histograms(
    vertebral_values: dict[str, np.ndarray],
    output_path: Path | str,
) -> Path:
    """
    Save one intensity histogram for each vertebra.

    Histogram limits use the combined 1st–99th percentile
    only for visualization. No voxel values are modified.
    """

    if not vertebral_values:
        raise ValueError(
            "No vertebral intensity values supplied."
        )

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    all_values = np.concatenate(
        list(
            vertebral_values.values()
        )
    )

    display_min = float(
        np.percentile(
            all_values,
            1,
        )
    )

    display_max = float(
        np.percentile(
            all_values,
            99,
        )
    )

    fig, axes = plt.subplots(
        len(vertebral_values),
        1,
        figsize=(
            10,
            3 * len(vertebral_values),
        ),
        sharex=True,
    )

    if len(vertebral_values) == 1:
        axes = [axes]

    for ax, (
        name,
        values,
    ) in zip(
        axes,
        vertebral_values.items(),
    ):
        ax.hist(
            values,
            bins=100,
            range=(
                display_min,
                display_max,
            ),
        )

        median = float(
            np.median(values)
        )

        ax.axvline(
            median,
            linestyle="--",
            linewidth=1,
        )

        ax.set_title(
            f"{name} intensity distribution"
        )

        ax.set_ylabel(
            "Voxel count"
        )

        ax.grid(
            alpha=0.2
        )

    axes[-1].set_xlabel(
        "CT intensity value"
    )

    fig.suptitle(
        "L1–L5 Vertebral CT Intensity Distributions"
    )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=160,
        bbox_inches="tight",
    )

    plt.close(fig)

    return output_path.resolve()