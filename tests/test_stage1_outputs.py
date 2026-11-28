from pathlib import Path
import sys
import json

import numpy as np
import SimpleITK as sitk


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))


from spinepipe.preprocess import create_valid_fov_mask
from spinepipe.reporting import save_json_report


def test_save_json_report(tmp_path: Path) -> None:
    report = {
        "size_xyz": (10, 20, 30),
        "warnings": [],
    }

    output = tmp_path / "report.json"

    result = save_json_report(
        report,
        output,
    )

    assert result.exists()

    with result.open(
        "r",
        encoding="utf-8",
    ) as file:
        loaded = json.load(file)

    assert loaded["size_xyz"] == [10, 20, 30]


def test_create_valid_fov_mask() -> None:
    array = np.zeros(
        (4, 5, 6),
        dtype=np.int16,
    )

    array[:, :, :2] = -3024

    image = sitk.GetImageFromArray(
        array
    )

    image.SetSpacing(
        (0.5, 0.5, 1.25)
    )

    mask = create_valid_fov_mask(
        image,
        padding_value=-3024,
    )

    mask_array = sitk.GetArrayFromImage(
        mask
    )

    assert mask_array[:, :, :2].sum() == 0
    assert np.all(
        mask_array[:, :, 2:] == 1
    )

    assert mask.GetSpacing() == image.GetSpacing()
    assert mask.GetOrigin() == image.GetOrigin()
    assert mask.GetDirection() == image.GetDirection()