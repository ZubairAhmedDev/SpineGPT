from __future__ import annotations

import numpy as np
import SimpleITK as sitk


def create_valid_fov_mask(
    image: sitk.Image,
    *,
    padding_value: float,
) -> sitk.Image:
    """Create a binary mask excluding a verified padding value.

    Output:
        1 = valid reconstructed CT region
        0 = padding region

    The original CT is not modified.
    """

    if image.GetDimension() != 3:
        raise ValueError(
            f"Expected a 3D image, received {image.GetDimension()}D."
        )

    array = sitk.GetArrayViewFromImage(image)

    valid_array = (
        array != padding_value
    ).astype(np.uint8)

    mask = sitk.GetImageFromArray(
        valid_array
    )

    mask.CopyInformation(image)

    return mask
