from __future__ import annotations

import math


CALIBRATIONS = {
    "native": {
        "slope": 0.70,
        "intercept": 17.8,
        "description": (
            "Native/non-contrast CT calibration"
        ),
    },
    "contrast": {
        "slope": 0.71,
        "intercept": 13.82,
        "description": (
            "Contrast-enhanced CT calibration"
        ),
    },
}


def hu_to_bmd(
    hu: float,
    *,
    calibration: str,
) -> float:
    """
    Convert a CT HU value to estimated QCT-equivalent BMD.

    Parameters
    ----------
    hu:
        CT intensity interpreted as Hounsfield Units.

    calibration:
        Either:
            "native"
            "contrast"

    Returns
    -------
    float
        Estimated BMD in mg/cm^3.

    Notes
    -----
    This function performs only the published linear conversion.
    It does not prove that the source CT is quantitatively
    calibrated for BMD.
    """

    if calibration not in CALIBRATIONS:
        raise ValueError(
            f"Unknown calibration '{calibration}'. "
            f"Expected one of: "
            f"{list(CALIBRATIONS.keys())}"
        )

    if not math.isfinite(hu):
        raise ValueError(
            "HU value must be finite."
        )

    parameters = CALIBRATIONS[
        calibration
    ]

    slope = parameters[
        "slope"
    ]

    intercept = parameters[
        "intercept"
    ]

    bmd = (
        intercept
        + slope * hu
    )

    return float(bmd)


def convert_hu_summary(
    *,
    mean_hu: float,
    median_hu: float,
    calibration: str,
) -> dict[str, float | str]:
    """
    Convert both mean and median HU to BMD estimates.
    """

    return {
        "calibration": calibration,
        "mean_hu": float(mean_hu),
        "median_hu": float(median_hu),
        "bmd_from_mean_mg_cm3": hu_to_bmd(
            mean_hu,
            calibration=calibration,
        ),
        "bmd_from_median_mg_cm3": hu_to_bmd(
            median_hu,
            calibration=calibration,
        ),
    }