from pathlib import Path
import sys

import pytest
import SimpleITK as sitk


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from spinepipe.io import (
    get_case_name,
    load_ct_image,
    resolve_ct_path,
)


def test_resolve_explicit_nifti_file(tmp_path: Path) -> None:
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)

    ct = raw / "case01.nii.gz"
    ct.touch()

    assert resolve_ct_path(ct, approved_root=raw) == ct.resolve()


def test_resolve_directory_with_one_nifti(tmp_path: Path) -> None:
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)

    ct = raw / "case01.nii"
    ct.touch()

    assert resolve_ct_path(raw, approved_root=raw) == ct.resolve()


def test_multiple_nifti_files_are_rejected(tmp_path: Path) -> None:
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)

    (raw / "case01.nii.gz").touch()
    (raw / "case02.nii.gz").touch()

    with pytest.raises(ValueError, match="Multiple NIfTI files"):
        resolve_ct_path(raw, approved_root=raw)


def test_non_nifti_file_is_rejected(tmp_path: Path) -> None:
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)

    text_file = raw / "notes.txt"
    text_file.touch()

    with pytest.raises(ValueError, match="not NIfTI"):
        resolve_ct_path(text_file, approved_root=raw)


def test_path_outside_approved_root_is_rejected(tmp_path: Path) -> None:
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)

    outside = tmp_path / "outside.nii.gz"
    outside.touch()

    with pytest.raises(
        ValueError,
        match="escapes the approved data directory",
    ):
        resolve_ct_path(outside, approved_root=raw)


def test_case_name_handles_nii_and_nii_gz() -> None:
    assert (
        get_case_name("sub-gl090_dir-ax_ct.nii.gz")
        == "sub-gl090_dir-ax_ct"
    )

    assert get_case_name("case.nii") == "case"


def test_load_ct_image_reads_3d_nifti(tmp_path: Path) -> None:
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)

    ct_path = raw / "case01.nii.gz"

    image = sitk.Image(
        [8, 9, 10],
        sitk.sitkInt16,
    )

    image.SetSpacing(
        (0.5, 0.5, 1.25)
    )

    sitk.WriteImage(
        image,
        str(ct_path),
    )

    loaded = load_ct_image(
        ct_path,
        approved_root=raw,
    )

    assert loaded.GetDimension() == 3
    assert loaded.GetSize() == (8, 9, 10)
    assert loaded.GetSpacing() == (0.5, 0.5, 1.25)


def test_load_ct_image_rejects_2d_image(tmp_path: Path) -> None:
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)

    image_path = raw / "case2d.nii.gz"

    image = sitk.Image(
        [8, 9],
        sitk.sitkInt16,
    )

    sitk.WriteImage(
        image,
        str(image_path),
    )

    with pytest.raises(
        ValueError,
        match="Expected a 3D CT volume",
    ):
        load_ct_image(
            image_path,
            approved_root=raw,
        )