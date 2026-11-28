"""Safe filesystem utilities for locating NIfTI CT inputs.

This module deliberately does not inspect HU values or perform segmentation.
Its responsibility is only to identify the intended CT file safely and
reproducibly.
"""

from pathlib import Path
import SimpleITK as sitk


def is_nifti_file(path: Path) -> bool:
    """Return True when *path* has a supported NIfTI filename extension."""
    name = path.name.lower()
    return name.endswith(".nii") or name.endswith(".nii.gz")


def _ensure_within_root(path: Path, approved_root: Path) -> None:
    """Reject paths that resolve outside an approved project data directory."""
    try:
        path.relative_to(approved_root)
    except ValueError as exc:
        raise ValueError(
            f"Input path escapes the approved data directory: {path}"
        ) from exc


def resolve_ct_path(
    input_path: Path | str,
    *,
    approved_root: Path | str | None = None,
) -> Path:
    """Resolve exactly one NIfTI CT file from a file or directory.

    Parameters
    ----------
    input_path:
        Path to one .nii/.nii.gz file, or a directory containing exactly one
        such file.
    approved_root:
        Optional directory boundary. When supplied, the resolved input and CT
        must remain inside this directory.

    Returns
    -------
    pathlib.Path
        Absolute, resolved path to exactly one NIfTI file.

    Raises
    ------
    FileNotFoundError
        If the input or a NIfTI file does not exist.
    ValueError
        If the path is outside the approved root, has the wrong extension, or
        a directory contains more than one NIfTI file.
    """
    candidate = Path(input_path).expanduser().resolve()

    root: Path | None = None
    if approved_root is not None:
        root = Path(approved_root).expanduser().resolve()
        if not root.exists() or not root.is_dir():
            raise FileNotFoundError(
                f"Approved data directory does not exist: {root}"
            )
        _ensure_within_root(candidate, root)

    if not candidate.exists():
        raise FileNotFoundError(f"Input path does not exist: {candidate}")

    if candidate.is_file():
        if not is_nifti_file(candidate):
            raise ValueError(f"Input file is not NIfTI: {candidate}")
        return candidate

    if not candidate.is_dir():
        raise ValueError(f"Input path is neither a file nor directory: {candidate}")

    ct_files = sorted(
        path.resolve()
        for path in candidate.iterdir()
        if path.is_file() and is_nifti_file(path)
    )

    if not ct_files:
        raise FileNotFoundError(
            f"No .nii or .nii.gz files were found in: {candidate}"
        )

    if len(ct_files) > 1:
        names = ", ".join(path.name for path in ct_files)
        raise ValueError(
            "Multiple NIfTI files were found. Choose one explicitly instead "
            f"of allowing the program to guess: {names}"
        )

    ct_path = ct_files[0]
    if root is not None:
        _ensure_within_root(ct_path, root)

    return ct_path

def load_ct_image(
    input_path: Path | str,
    *,
    approved_root: Path | str | None = None,
) -> sitk.Image:
    """Safely load one 3D scalar NIfTI CT image.

    Parameters
    ----------
    input_path:
        Path to one NIfTI file or to a directory containing exactly one
        NIfTI file.

    approved_root:
        Optional filesystem boundary. The resolved CT must remain inside
        this directory.

    Returns
    -------
    SimpleITK.Image
        The loaded 3D scalar medical image.

    Raises
    ------
    FileNotFoundError
        If the requested input cannot be found.

    ValueError
        If the path is invalid, the NIfTI cannot be read, or the image is
        not a supported 3D scalar volume.
    """

    ct_path = resolve_ct_path(
        input_path,
        approved_root=approved_root,
    )

    try:
        image = sitk.ReadImage(str(ct_path))
    except RuntimeError as exc:
        raise ValueError(
            f"Unable to read NIfTI image: {ct_path}"
        ) from exc

    if image.GetDimension() != 3:
        raise ValueError(
            f"Expected a 3D CT volume, but received "
            f"{image.GetDimension()}D: {ct_path}"
        )

    if image.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError(
            f"Expected a scalar CT volume, but received a "
            f"{image.GetNumberOfComponentsPerPixel()}-component image."
        )

    if any(size <= 0 for size in image.GetSize()):
        raise ValueError(
            f"CT contains an invalid image size: {image.GetSize()}"
        )

    return image

def get_case_name(ct_path: Path | str) -> str:
    """Return a stable case name with .nii or .nii.gz removed."""
    name = Path(ct_path).name
    lower_name = name.lower()

    if lower_name.endswith(".nii.gz"):
        return name[:-7]
    if lower_name.endswith(".nii"):
        return name[:-4]

    raise ValueError(f"Cannot derive case name from non-NIfTI file: {ct_path}")
