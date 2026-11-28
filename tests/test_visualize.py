from pathlib import Path
import sys

import numpy as np
import SimpleITK as sitk


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from spinepipe.visualize import (
    save_orthogonal_views,
    save_padding_check,
)


def test_save_orthogonal_views_creates_png(
    tmp_path: Path,
) -> None:
    array = np.zeros(
        (6, 8, 10),
        dtype=np.int16,
    )

    image = sitk.GetImageFromArray(array)

    image.SetSpacing(
        (0.5, 0.5, 2.0)
    )

    output = tmp_path / "views.png"

    result = save_orthogonal_views(
        image,
        output,
    )

    assert result.exists()
    assert result.suffix == ".png"
    assert result.stat().st_size > 0


def test_save_padding_check_creates_png(
    tmp_path: Path,
) -> None:
    array = np.zeros(
        (6, 8, 10),
        dtype=np.int16,
    )

    array[:, :, :2] = -3024

    image = sitk.GetImageFromArray(array)

    image.SetSpacing(
        (0.5, 0.5, 2.0)
    )

    output = tmp_path / "padding.png"

    result = save_padding_check(
        image,
        output,
        candidate_value=-3024,
    )

    assert result.exists()
    assert result.suffix == ".png"
    assert result.stat().st_size > 0