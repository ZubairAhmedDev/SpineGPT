from __future__ import annotations

import math
from typing import Any


# QCT BMD -> superior-inferior elastic modulus
EZZ_INTERCEPT_MPA = -34.7
EZZ_SLOPE = 3.230

# Original method replaces negative Ezz with 0.1 kPa.
MINIMUM_EZZ_MPA = 0.0001

# Orthotropic ratios
EXX_TO_EZZ = 0.333
EYY_TO_EZZ = 0.333

GXY_TO_EZZ = 0.121
GXZ_TO_EZZ = 0.157
GYZ_TO_EZZ = 0.157

NU_XY = 0.381
NU_XZ = 0.104
NU_YZ = 0.104


def bmd_to_ezz(
    bmd_mg_cm3: float,
) -> tuple[float, float, bool]:
    """
    Convert QCT-equivalent BMD into superior-inferior
    Young's modulus Ezz.

    Parameters
    ----------
    bmd_mg_cm3:
        Bone mineral density in mg/cm^3.

    Returns
    -------
    tuple
        (
            final Ezz in MPa,
            raw Ezz before lower-bound correction,
            whether the lower bound was applied
        )
    """

    if not math.isfinite(bmd_mg_cm3):
        raise ValueError(
            "BMD must be a finite value."
        )

    if bmd_mg_cm3 < 0:
        raise ValueError(
            "BMD cannot be negative."
        )

    raw_ezz = (
        EZZ_INTERCEPT_MPA
        + EZZ_SLOPE * bmd_mg_cm3
    )

    floor_applied = (
        raw_ezz < MINIMUM_EZZ_MPA
    )

    final_ezz = max(
        raw_ezz,
        MINIMUM_EZZ_MPA,
    )

    return (
        float(final_ezz),
        float(raw_ezz),
        floor_applied,
    )


def build_orthotropic_material(
    bmd_mg_cm3: float,
) -> dict[str, Any]:
    """
    Generate prototype orthotropic vertebral
    material properties from QCT-equivalent BMD.

    All elastic and shear moduli are returned in MPa.
    """

    ezz, raw_ezz, floor_applied = (
        bmd_to_ezz(
            bmd_mg_cm3
        )
    )

    exx = EXX_TO_EZZ * ezz
    eyy = EYY_TO_EZZ * ezz

    gxy = GXY_TO_EZZ * ezz
    gxz = GXZ_TO_EZZ * ezz
    gyz = GYZ_TO_EZZ * ezz

    return {
        "bmd_mg_cm3": float(
            bmd_mg_cm3
        ),
        "raw_Ezz_MPa": raw_ezz,
        "Ezz_MPa": ezz,
        "Exx_MPa": float(exx),
        "Eyy_MPa": float(eyy),
        "Gxy_MPa": float(gxy),
        "Gxz_MPa": float(gxz),
        "Gyz_MPa": float(gyz),
        "nu_xy": NU_XY,
        "nu_xz": NU_XZ,
        "nu_yz": NU_YZ,
        "minimum_modulus_applied": (
            floor_applied
        ),
    }