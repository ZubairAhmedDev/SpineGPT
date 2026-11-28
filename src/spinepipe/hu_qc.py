from __future__ import annotations

from typing import Any

import numpy as np
import SimpleITK as sitk


def analyze_hu_behavior(
    ct_image: sitk.Image,
) -> dict[str, Any]:
    """
    Inspect CT intensity behavior.

    This is a QC step only. It does not prove scanner calibration.
    """

    if ct_image.GetDimension() != 3:
        raise ValueError(
            "Expected a 3D CT image."
        )

    array = sitk.GetArrayViewFromImage(
        ct_image
    )

    values = array.astype(
        np.float64,
        copy=False,
    )

    finite = values[
        np.isfinite(values)
    ]

    if finite.size == 0:
        raise ValueError(
            "CT contains no finite values."
        )

    total = int(
        finite.size
    )

    def count_range(
        low: float,
        high: float,
    ) -> int:
        return int(
            np.count_nonzero(
                (finite >= low)
                & (finite <= high)
            )
        )

    minimum = float(
        np.min(finite)
    )

    maximum = float(
        np.max(finite)
    )

    min_count = int(
        np.count_nonzero(
            finite == minimum
        )
    )

    max_count = int(
        np.count_nonzero(
            finite == maximum
        )
    )

    air_like = count_range(
        -1100,
        -800,
    )

    soft_tissue_like = count_range(
        -100,
        100,
    )

    bone_like = count_range(
        150,
        2000,
    )

    very_low = int(
        np.count_nonzero(
            finite < -1500
        )
    )

    very_high = int(
        np.count_nonzero(
            finite > 3000
        )
    )

    percentiles = np.percentile(
        finite,
        [
            0.1,
            1,
            5,
            50,
            95,
            99,
            99.9,
        ],
    )

    return {
        "voxel_count": total,
        "minimum": minimum,
        "maximum": maximum,
        "minimum_count": min_count,
        "minimum_fraction": (
            min_count / total
        ),
        "maximum_count": max_count,
        "maximum_fraction": (
            max_count / total
        ),
        "air_like_count": air_like,
        "air_like_fraction": (
            air_like / total
        ),
        "soft_tissue_like_count": (
            soft_tissue_like
        ),
        "soft_tissue_like_fraction": (
            soft_tissue_like / total
        ),
        "bone_like_count": bone_like,
        "bone_like_fraction": (
            bone_like / total
        ),
        "below_minus_1500_count": (
            very_low
        ),
        "below_minus_1500_fraction": (
            very_low / total
        ),
        "above_3000_count": (
            very_high
        ),
        "above_3000_fraction": (
            very_high / total
        ),
        "percentile_0_1": float(
            percentiles[0]
        ),
        "percentile_1": float(
            percentiles[1]
        ),
        "percentile_5": float(
            percentiles[2]
        ),
        "median": float(
            percentiles[3]
        ),
        "percentile_95": float(
            percentiles[4]
        ),
        "percentile_99": float(
            percentiles[5]
        ),
        "percentile_99_9": float(
            percentiles[6]
        ),
    }